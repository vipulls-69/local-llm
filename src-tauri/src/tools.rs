use chrono::{Local, Utc};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::PathBuf;
use std::time::Duration;
use tauri::{AppHandle, Manager};
use tokio::fs;

#[derive(Serialize, Deserialize, Clone)]
struct SavedNote {
    id: u64,
    content: String,
    saved_at: String,
}

/// OpenAI-compatible function schemas passed to llama-server.
pub fn tool_definitions(allow_online: bool) -> Vec<Value> {
    let mut tools = vec![
        json!({
            "type": "function",
            "function": {
                "name": "get_current_datetime",
                "description": "Get the user's current local date, day of the week, current local time, UTC time, and timezone. Call this whenever the user asks about today's date, the time, day of the week, or relative dates like tomorrow or next week.",
                "parameters": {
                    "type": "object",
                    "properties": {},
                    "required": []
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "calculate_math",
                "description": "Accurately evaluate a math expression. Supports +, -, *, /, ^ (exponents), parentheses, percentages (like 18% * 148.50), and functions sqrt(), round(), floor(), ceil(), abs().",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "expression": {
                            "type": "string",
                            "description": "Math expression to evaluate, e.g. '(148.50 * 1.18) / 4' or '2500 * (1 + 0.07)^5'"
                        }
                    },
                    "required": ["expression"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "manage_notes",
                "description": "Save, list, or remove personal notes and reminders stored privately on the user's computer.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": ["save", "list", "delete"],
                            "description": "Choose 'save' to remember new info, 'list' to read saved notes, or 'delete' to remove matching notes."
                        },
                        "content": {
                            "type": "string",
                            "description": "For 'save': the note text to remember. For 'list' or 'delete': optional keyword filter."
                        }
                    },
                    "required": ["action"]
                }
            }
        }),
    ];

    if allow_online {
        tools.push(json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get live current weather conditions (temperature, feels-like, humidity, wind, and sky conditions) for any city or location.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {
                            "type": "string",
                            "description": "City or place name, e.g. 'Tokyo' or 'Chicago'"
                        }
                    },
                    "required": ["city"]
                }
            }
        }));

        tools.push(json!({
            "type": "function",
            "function": {
                "name": "search_reference",
                "description": "Look up factual background information from Wikipedia about a person, place, organization, concept, or event.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Short search query, e.g. 'Golden Gate Bridge' or 'Marie Curie'"
                        }
                    },
                    "required": ["query"]
                }
            }
        }));
    }

    tools
}

/// People-friendly status text shown in the chat UI while a tool runs or finishes.
pub fn friendly_tool_label(name: &str, args: &Value, done: bool) -> String {
    match name {
        "get_current_datetime" => {
            if done {
                "Checked current date & time".into()
            } else {
                "Checking date & time...".into()
            }
        }
        "calculate_math" => {
            if done {
                "Calculated exact result".into()
            } else {
                "Running calculation...".into()
            }
        }
        "get_weather" => {
            let city = args["city"].as_str().unwrap_or("location").trim();
            if done {
                format!("Checked live weather for {city}")
            } else {
                format!("Checking weather for {city}...")
            }
        }
        "search_reference" => {
            let q = args["query"].as_str().unwrap_or("topic").trim();
            if done {
                format!("Looked up \"{q}\"")
            } else {
                format!("Looking up \"{q}\"...")
            }
        }
        "manage_notes" => match args["action"].as_str().unwrap_or("list") {
            "save" => {
                if done {
                    "Saved to your private notes".into()
                } else {
                    "Saving note...".into()
                }
            }
            "delete" => {
                if done {
                    "Updated your notes".into()
                } else {
                    "Updating notes...".into()
                }
            }
            _ => {
                if done {
                    "Checked your saved notes".into()
                } else {
                    "Checking saved notes...".into()
                }
            }
        },
        _ => {
            if done {
                "Completed helper step".into()
            } else {
                "Working...".into()
            }
        }
    }
}

pub async fn execute_tool(
    app: &AppHandle,
    http: &reqwest::Client,
    name: &str,
    args: &Value,
) -> String {
    match name {
        "get_current_datetime" => run_datetime(),
        "calculate_math" => {
            let expr = args["expression"].as_str().unwrap_or("");
            run_math(expr)
        }
        "manage_notes" => {
            let action = args["action"].as_str().unwrap_or("list");
            let content = args["content"].as_str().unwrap_or("");
            run_notes(app, action, content).await
        }
        "get_weather" => {
            let city = args["city"].as_str().unwrap_or("");
            run_weather(http, city).await
        }
        "search_reference" => {
            let query = args["query"].as_str().unwrap_or("");
            run_reference_search(http, query).await
        }
        other => json!({ "error": format!("Unknown tool: {other}") }).to_string(),
    }
}

fn run_datetime() -> String {
    let local = Local::now();
    let utc = Utc::now();
    json!({
        "local_date": local.format("%A, %B %d, %Y").to_string(),
        "iso_date": local.format("%Y-%m-%d").to_string(),
        "day_of_week": local.format("%A").to_string(),
        "local_time_12h": local.format("%I:%M %p").to_string(),
        "local_time_24h": local.format("%H:%M:%S").to_string(),
        "timezone_offset": local.format("%:z").to_string(),
        "utc_timestamp": utc.to_rfc3339()
    })
    .to_string()
}

fn run_math(raw_expr: &str) -> String {
    let cleaned: String = raw_expr
        .chars()
        .filter(|&c| !matches!(c, ',' | '$' | '€' | '£' | '₹' | '_'))
        .collect();

    if cleaned.trim().is_empty() {
        return json!({ "error": "Empty expression" }).to_string();
    }

    match eval_math_expression(&cleaned) {
        Ok(value) => {
            let formatted = if (value - value.round()).abs() < 1e-10 && value.abs() < 1e15 {
                format!("{}", value.round() as i64)
            } else {
                let s = format!("{value:.6}");
                s.trim_end_matches('0').trim_end_matches('.').to_string()
            };
            json!({
                "expression": raw_expr,
                "result": formatted,
                "rounded_two_decimals": format!("{value:.2}")
            })
            .to_string()
        }
        Err(err) => json!({
            "expression": raw_expr,
            "error": err
        })
        .to_string(),
    }
}

fn notes_file_path(app: &AppHandle) -> Result<PathBuf, String> {
    let base = app
        .path()
        .app_local_data_dir()
        .map_err(|e| format!("Cannot access app data folder: {e}"))?;
    Ok(base.join("assistant_notes.json"))
}

async fn load_notes(path: &PathBuf) -> Vec<SavedNote> {
    if let Ok(text) = fs::read_to_string(path).await {
        if let Ok(notes) = serde_json::from_str::<Vec<SavedNote>>(&text) {
            return notes;
        }
    }
    Vec::new()
}

async fn run_notes(app: &AppHandle, action: &str, content: &str) -> String {
    let Ok(path) = notes_file_path(app) else {
        return json!({ "error": "Could not access local notes storage." }).to_string();
    };
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent).await;
    }

    let mut notes = load_notes(&path).await;
    let trimmed = content.trim();

    match action {
        "save" => {
            if trimmed.is_empty() {
                return json!({ "error": "Note content cannot be empty." }).to_string();
            }
            let next_id = notes.last().map(|n| n.id + 1).unwrap_or(1);
            let stamp = Local::now().format("%Y-%m-%d %I:%M %p").to_string();
            let note = SavedNote {
                id: next_id,
                content: trimmed.to_string(),
                saved_at: stamp,
            };
            notes.push(note.clone());
            if notes.len() > 200 {
                let overflow = notes.len() - 200;
                notes.drain(0..overflow);
            }
            if let Ok(serialized) = serde_json::to_string_pretty(&notes) {
                let _ = fs::write(&path, serialized).await;
            }
            json!({ "status": "saved", "note": note }).to_string()
        }
        "delete" => {
            let before = notes.len();
            if trimmed.is_empty() {
                return json!({ "error": "Provide a keyword to delete a matching note." }).to_string();
            }
            let needle = trimmed.to_lowercase();
            notes.retain(|n| {
                !n.content.to_lowercase().contains(&needle) && n.id.to_string() != needle
            });
            let removed = before.saturating_sub(notes.len());
            if let Ok(serialized) = serde_json::to_string_pretty(&notes) {
                let _ = fs::write(&path, serialized).await;
            }
            json!({ "status": "deleted", "removed_count": removed }).to_string()
        }
        _ => {
            let needle = trimmed.to_lowercase();
            let filtered: Vec<&SavedNote> = notes
                .iter()
                .filter(|n| needle.is_empty() || n.content.to_lowercase().contains(&needle))
                .collect();
            json!({
                "count": filtered.len(),
                "notes": filtered
            })
            .to_string()
        }
    }
}

fn url_encode(input: &str) -> String {
    let mut out = String::with_capacity(input.len() * 2);
    for b in input.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

fn describe_wmo_code(code: i64) -> &'static str {
    match code {
        0 => "Clear sky",
        1 => "Mainly clear",
        2 => "Partly cloudy",
        3 => "Overcast",
        45 | 48 => "Foggy",
        51 | 53 | 55 => "Drizzle",
        56 | 57 => "Freezing drizzle",
        61 | 63 | 65 => "Rain",
        66 | 67 => "Freezing rain",
        71 | 73 | 75 | 77 => "Snow",
        80..=82 => "Rain showers",
        85 | 86 => "Snow showers",
        95..=99 => "Thunderstorm",
        _ => "Mixed conditions",
    }
}

async fn run_weather(http: &reqwest::Client, city: &str) -> String {
    let trimmed = city.trim();
    if trimmed.is_empty() {
        return json!({ "error": "City name is required." }).to_string();
    }

    let geo_url = format!(
        "https://geocoding-api.open-meteo.com/v1/search?name={}&count=1&language=en&format=json",
        url_encode(trimmed)
    );

    let Ok(geo_resp) = http.get(&geo_url).timeout(Duration::from_secs(6)).send().await else {
        return json!({
            "error": "Weather lookup unavailable right now (computer may be offline)."
        })
        .to_string();
    };

    let Ok(geo_json) = geo_resp.json::<Value>().await else {
        return json!({ "error": "Could not read location response." }).to_string();
    };

    let Some(place) = geo_json["results"].as_array().and_then(|arr| arr.first()) else {
        return json!({ "error": format!("Could not find a location matching '{trimmed}'.") })
            .to_string();
    };

    let lat = place["latitude"].as_f64().unwrap_or(0.0);
    let lon = place["longitude"].as_f64().unwrap_or(0.0);
    let resolved_name = place["name"].as_str().unwrap_or(trimmed);
    let region = place["admin1"].as_str().unwrap_or("");
    let country = place["country"].as_str().unwrap_or("");

    let wx_url = format!(
        "https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}&current=temperature_2m,apparent_temperature,relative_humidity_2m,wind_speed_10m,weather_code&timezone=auto"
    );

    let Ok(wx_resp) = http.get(&wx_url).timeout(Duration::from_secs(6)).send().await else {
        return json!({ "error": "Could not reach weather forecast service." }).to_string();
    };

    let Ok(wx_json) = wx_resp.json::<Value>().await else {
        return json!({ "error": "Invalid weather data received." }).to_string();
    };

    let cur = &wx_json["current"];
    let temp_c = cur["temperature_2m"].as_f64().unwrap_or(0.0);
    let feels_c = cur["apparent_temperature"].as_f64().unwrap_or(temp_c);
    let temp_f = temp_c * 9.0 / 5.0 + 32.0;
    let feels_f = feels_c * 9.0 / 5.0 + 32.0;
    let humidity = cur["relative_humidity_2m"].as_i64().unwrap_or(0);
    let wind_kmh = cur["wind_speed_10m"].as_f64().unwrap_or(0.0);
    let code = cur["weather_code"].as_i64().unwrap_or(-1);

    json!({
        "location": format!("{resolved_name}{}{}",
            if region.is_empty() { "".into() } else { format!(", {region}") },
            if country.is_empty() { "".into() } else { format!(", {country}") }
        ),
        "condition": describe_wmo_code(code),
        "temperature_celsius": format!("{temp_c:.1} °C"),
        "temperature_fahrenheit": format!("{temp_f:.1} °F"),
        "feels_like_celsius": format!("{feels_c:.1} °C"),
        "feels_like_fahrenheit": format!("{feels_f:.1} °F"),
        "humidity_percent": humidity,
        "wind_kmh": format!("{wind_kmh:.1} km/h")
    })
    .to_string()
}

fn strip_html_tags(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut inside_tag = false;
    for ch in input.chars() {
        match ch {
            '<' => inside_tag = true,
            '>' => inside_tag = false,
            _ if !inside_tag => out.push(ch),
            _ => {}
        }
    }
    out.replace("&quot;", "\"")
        .replace("&amp;", "&")
        .replace("&#039;", "'")
}

async fn run_reference_search(http: &reqwest::Client, query: &str) -> String {
    let trimmed = query.trim();
    if trimmed.is_empty() {
        return json!({ "error": "Search query is empty." }).to_string();
    }

    let url = format!(
        "https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch={}&srlimit=3&utf8=1&format=json",
        url_encode(trimmed)
    );

    let Ok(resp) = http.get(&url).timeout(Duration::from_secs(6)).send().await else {
        return json!({
            "error": "Reference lookup unavailable offline. Answer using general knowledge if possible and mention you are offline."
        })
        .to_string();
    };

    let Ok(data) = resp.json::<Value>().await else {
        return json!({ "error": "Could not parse reference search response." }).to_string();
    };

    let items: Vec<Value> = data["query"]["search"]
        .as_array()
        .map(|arr| {
            arr.iter()
                .map(|item| {
                    json!({
                        "title": item["title"].as_str().unwrap_or(""),
                        "summary_snippet": strip_html_tags(item["snippet"].as_str().unwrap_or(""))
                    })
                })
                .collect()
        })
        .unwrap_or_default();

    json!({
        "query": trimmed,
        "results": items
    })
    .to_string()
}

// --- Minimal recursive-descent math parser ---

struct MathParser {
    chars: Vec<char>,
    pos: usize,
}

fn eval_math_expression(input: &str) -> Result<f64, String> {
    let mut parser = MathParser {
        chars: input.chars().collect(),
        pos: 0,
    };
    let value = parser.parse_expr()?;
    parser.skip_ws();
    if parser.pos < parser.chars.len() {
        return Err(format!("Unexpected character '{}'", parser.chars[parser.pos]));
    }
    if !value.is_finite() {
        return Err("Result is undefined or out of range.".into());
    }
    Ok(value)
}

impl MathParser {
    fn skip_ws(&mut self) {
        while self.pos < self.chars.len() && self.chars[self.pos].is_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&mut self) -> Option<char> {
        self.skip_ws();
        self.chars.get(self.pos).copied()
    }

    fn parse_expr(&mut self) -> Result<f64, String> {
        let mut val = self.parse_term()?;
        while let Some(op) = self.peek() {
            if op == '+' || op == '-' {
                self.pos += 1;
                let rhs = self.parse_term()?;
                val = if op == '+' { val + rhs } else { val - rhs };
            } else {
                break;
            }
        }
        Ok(val)
    }

    fn parse_term(&mut self) -> Result<f64, String> {
        let mut val = self.parse_power()?;
        while let Some(op) = self.peek() {
            if op == '*' || op == '/' {
                self.pos += 1;
                let rhs = self.parse_power()?;
                if op == '/' {
                    if rhs == 0.0 {
                        return Err("Cannot divide by zero.".into());
                    }
                    val /= rhs;
                } else {
                    val *= rhs;
                }
            } else {
                break;
            }
        }
        Ok(val)
    }

    fn parse_power(&mut self) -> Result<f64, String> {
        let base = self.parse_unary()?;
        if self.peek() == Some('^') {
            self.pos += 1;
            let exp = self.parse_power()?;
            Ok(base.powf(exp))
        } else {
            Ok(base)
        }
    }

    fn parse_unary(&mut self) -> Result<f64, String> {
        match self.peek() {
            Some('+') => {
                self.pos += 1;
                self.parse_unary()
            }
            Some('-') => {
                self.pos += 1;
                Ok(-self.parse_unary()?)
            }
            _ => self.parse_postfix(),
        }
    }

    fn parse_postfix(&mut self) -> Result<f64, String> {
        let mut val = self.parse_primary()?;
        while self.peek() == Some('%') {
            self.pos += 1;
            val /= 100.0;
        }
        Ok(val)
    }

    fn parse_primary(&mut self) -> Result<f64, String> {
        self.skip_ws();
        let Some(ch) = self.peek() else {
            return Err("Unexpected end of math expression.".into());
        };

        if ch == '(' {
            self.pos += 1;
            let val = self.parse_expr()?;
            if self.peek() != Some(')') {
                return Err("Missing closing parenthesis ')'.".into());
            }
            self.pos += 1;
            return Ok(val);
        }

        if ch.is_ascii_alphabetic() {
            let start = self.pos;
            while self.pos < self.chars.len() && self.chars[self.pos].is_ascii_alphabetic() {
                self.pos += 1;
            }
            let ident: String = self.chars[start..self.pos]
                .iter()
                .collect::<String>()
                .to_lowercase();
            return match ident.as_str() {
                "pi" => Ok(std::f64::consts::PI),
                "e" => Ok(std::f64::consts::E),
                func => {
                    if self.peek() != Some('(') {
                        return Err(format!("Expected '(' after {func}"));
                    }
                    self.pos += 1;
                    let arg = self.parse_expr()?;
                    if self.peek() != Some(')') {
                        return Err(format!("Missing ')' after {func} argument"));
                    }
                    self.pos += 1;
                    match func {
                        "sqrt" => Ok(arg.sqrt()),
                        "abs" => Ok(arg.abs()),
                        "round" => Ok(arg.round()),
                        "floor" => Ok(arg.floor()),
                        "ceil" => Ok(arg.ceil()),
                        _ => Err(format!("Unsupported math function '{func}'")),
                    }
                }
            };
        }

        if ch.is_ascii_digit() || ch == '.' {
            let start = self.pos;
            while self.pos < self.chars.len()
                && (self.chars[self.pos].is_ascii_digit() || self.chars[self.pos] == '.')
            {
                self.pos += 1;
            }
            let num_str: String = self.chars[start..self.pos].iter().collect();
            return num_str
                .parse::<f64>()
                .map_err(|_| format!("Invalid number '{num_str}'"));
        }

        Err(format!("Unexpected token '{ch}'"))
    }
}
