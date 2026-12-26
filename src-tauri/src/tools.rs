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

#[derive(Serialize, Deserialize, Clone)]
struct TodoItem {
    id: u64,
    task: String,
    category: String,
    completed: bool,
    created_at: String,
}

/// Builds the dynamic system prompt with today's live clock so the model immediately knows
/// its pretraining cutoff is older than today and must use tools for current/specific facts.
pub fn build_system_prompt(allow_online: bool) -> String {
    let now = Local::now();
    let today = now.format("%A, %B %d, %Y").to_string();
    let time_now = now.format("%I:%M %p (%:z)").to_string();

    let online_rules = if allow_online {
        "- MANDATORY WEB LOOKUP: Your built-in training memory is outdated and incomplete for exact dates. \
Whenever the user asks about ANY movie, TV show, game, product, release date, schedule, celebrity, company, \
sporting event, price, current event, or specific factual topic, you MUST call `web_search` (or `get_latest_news` for recent headlines) \
BEFORE answering — even if you think you already know the year or answer.\n\
- If the user includes an http:// or https:// link, call `read_webpage` to read it.\n\
- For currency conversions (like USD to INR or EUR), call `convert_currency`.\n\
- For English word meanings or synonyms, call `define_word`.\n\
- For weather in any city, call `get_weather`."
    } else {
        "- Web lookup is currently turned OFF by the user. Answer using offline tools and clearly mention if an exact live date or price requires turning Web Lookup back on."
    };

    format!(
        "You are a warm, helpful, everyday personal assistant running privately on the user's computer.\n\
Current local date: {today}. Current local time: {time_now}.\n\
Guidelines:\n\
- Write in clear, natural, everyday language without technical AI jargon, internal tool names, or raw JSON.\n\
- When a tool gives you exact dates (such as theatrical release dates by country), numbers, or prices, include those exact dates and details in your reply instead of vague years.\n\
- Call `calculate_math` for arithmetic, percentages, discounts, tips, EMI/interest, or bill splits.\n\
- Call `convert_units` for measurements (weight, height/length, temperature, cooking volume, speed).\n\
- Call `manage_tasks` for to-do items, shopping/grocery lists, or action checklists, and `manage_notes` for general personal facts/reminders.\n\
{online_rules}"
    )
}

/// Heuristic safety net: detects prompts where a small 2B model tends to guess from stale memory
/// instead of calling `web_search` on its own. Returns a clean search query when auto-prefetch helps.
pub fn detect_proactive_web_query(user_text: &str) -> Option<String> {
    let trimmed = user_text.trim();
    if trimmed.len() < 4 || trimmed.len() > 260 {
        return None;
    }
    let lower = trimmed.to_lowercase();

    // Skip obvious offline-only requests (notes, tasks, pure math, casual greetings, writing/editing)
    let offline_prefixes = [
        "hi",
        "hello",
        "hey",
        "thanks",
        "thank you",
        "good morning",
        "good evening",
        "remember ",
        "save a note",
        "add to my ",
        "my todo",
        "my to-do",
        "my shopping",
        "my notes",
        "rewrite ",
        "translate ",
        "summarize this:",
        "fix my grammar",
        "write an email",
        "draft a ",
    ];
    if offline_prefixes.iter().any(|p| lower == *p || lower.starts_with(p)) {
        return None;
    }
    if lower.contains("http://") || lower.contains("https://") {
        return None; // Handled by read_webpage
    }

    // High-signal factual / recency phrases that small models frequently hallucinate or answer vaguely
    let web_triggers = [
        "release date",
        "when does ",
        "when did ",
        "when is ",
        "coming out",
        "came out",
        "box office",
        "cast of",
        "trailer",
        "movie",
        "film",
        "episode",
        "season ",
        "latest ",
        "news ",
        "update on",
        "current price",
        "stock price",
        "who won",
        "score of",
        "who is the ceo",
        "who is the president",
        "who is the prime minister",
        "tell me about ",
        "what happened to ",
        "what happened in ",
        "specs of ",
        "review of ",
        "look up ",
        "search for ",
    ];

    let matched_trigger = web_triggers.iter().any(|kw| lower.contains(kw));

    // Also catch short entity questions with capitalized Proper Nouns (e.g., "Avengers Doomsday?", "What is Avengers Doomsday?")
    let proper_noun_words = trimmed
        .split_whitespace()
        .skip(1)
        .filter(|w| {
            w.chars()
                .next()
                .map(|c| c.is_ascii_uppercase())
                .unwrap_or(false)
        })
        .count();

    let entity_question = (lower.starts_with("what is ")
        || lower.starts_with("who is ")
        || lower.starts_with("where is ")
        || lower.starts_with("is "))
        && proper_noun_words >= 1;

    if !matched_trigger && !entity_question {
        return None;
    }

    // Strip conversational filler to form a crisp search query
    let mut query = trimmed
        .trim_matches(|c: char| c == '?' || c == '.' || c == '!')
        .to_string();
    for prefix in [
        "can you tell me about ",
        "could you tell me about ",
        "please tell me about ",
        "tell me about ",
        "can you look up ",
        "please look up ",
        "look up ",
        "search for ",
        "do you know when ",
        "do you know ",
    ] {
        if query.to_lowercase().starts_with(prefix) {
            query = query[prefix.len()..].trim().to_string();
            break;
        }
    }

    if query.len() >= 3 {
        Some(query)
    } else {
        None
    }
}

/// OpenAI-compatible function schemas passed to llama-server.
pub fn tool_definitions(allow_online: bool) -> Vec<Value> {
    let mut tools = vec![
        json!({
            "type": "function",
            "function": {
                "name": "get_current_datetime",
                "description": "Get the user's current local date, day of week, local time, and timezone. Call for date, time, or countdown/calendar math.",
                "parameters": { "type": "object", "properties": {}, "required": [] }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "calculate_math",
                "description": "Accurately evaluate math expressions: +, -, *, /, ^, parentheses, percentages (18% * 148.50), sqrt(), round(), floor(), ceil(), abs().",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "expression": {
                            "type": "string",
                            "description": "Math expression, e.g. '(148.50 * 1.18) / 4' or '5000 * (1 + 0.08)^3'"
                        }
                    },
                    "required": ["expression"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "convert_units",
                "description": "Convert everyday measurements offline: length/height (km, m, cm, mm, mi, ft, in), weight (kg, g, lb, oz), temperature (c, f, k), volume/cooking (l, ml, gal, cup, tbsp, tsp, fl_oz), and speed (kmh, mph).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "value": { "type": "number", "description": "Numeric amount to convert" },
                        "from_unit": { "type": "string", "description": "Source unit, e.g. 'km', 'lb', 'c', 'cup', 'ft'" },
                        "to_unit": { "type": "string", "description": "Target unit, e.g. 'mi', 'kg', 'f', 'ml', 'cm'" }
                    },
                    "required": ["value", "from_unit", "to_unit"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "manage_tasks",
                "description": "Manage the user's private to-do list, errands, or shopping/grocery checklist stored on this computer.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": ["add", "list", "complete", "delete"],
                            "description": "'add' new task/item, 'list' current items, 'complete' to check off a task, or 'delete' to remove it."
                        },
                        "task": {
                            "type": "string",
                            "description": "Task text when adding, or matching keyword/ID when completing or deleting."
                        },
                        "category": {
                            "type": "string",
                            "description": "Optional group like 'general', 'shopping', 'work', or 'errands'."
                        }
                    },
                    "required": ["action"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "manage_notes",
                "description": "Save, list, or delete personal notes, facts, and reminders stored privately on the user's computer.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": ["save", "list", "delete"],
                            "description": "'save' to remember info, 'list' to view saved notes, 'delete' to remove matching notes."
                        },
                        "content": {
                            "type": "string",
                            "description": "Note text for 'save', or optional search keyword for 'list'/'delete'."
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
                "name": "web_search",
                "description": "Search the live internet and Wikipedia in full detail. MUST be called for movies, release dates, schedules, people, companies, products, prices, events, or ANY factual question where exact up-to-date details matter.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Specific search query, e.g. 'Avengers Doomsday release date cast' or 'iPhone 17 specs'"
                        }
                    },
                    "required": ["query"]
                }
            }
        }));

        tools.push(json!({
            "type": "function",
            "function": {
                "name": "get_latest_news",
                "description": "Fetch live recent news headlines and publication dates on any topic, country, sport, or company.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "topic": {
                            "type": "string",
                            "description": "News topic or search phrase, e.g. 'technology', 'cricket India', or 'Avengers Doomsday'"
                        }
                    },
                    "required": ["topic"]
                }
            }
        }));

        tools.push(json!({
            "type": "function",
            "function": {
                "name": "read_webpage",
                "description": "Open and read the main text of a specific webpage URL pasted by the user so you can summarize or answer questions about it.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "url": {
                            "type": "string",
                            "description": "Full http:// or https:// URL to read"
                        }
                    },
                    "required": ["url"]
                }
            }
        }));

        tools.push(json!({
            "type": "function",
            "function": {
                "name": "convert_currency",
                "description": "Convert money between world currencies using live exchange rates (e.g. USD, INR, EUR, GBP, JPY, CAD, AUD, AED).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "amount": { "type": "number", "description": "Amount of money to convert, e.g. 150" },
                        "from_currency": { "type": "string", "description": "3-letter currency code, e.g. 'USD'" },
                        "to_currency": { "type": "string", "description": "3-letter currency code, e.g. 'INR' or 'EUR'" }
                    },
                    "required": ["amount", "from_currency", "to_currency"]
                }
            }
        }));

        tools.push(json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get live current weather conditions and today's high/low forecast for any city or town.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": { "type": "string", "description": "City name, e.g. 'Chandigarh', 'London', 'Tokyo'" }
                    },
                    "required": ["city"]
                }
            }
        }));

        tools.push(json!({
            "type": "function",
            "function": {
                "name": "define_word",
                "description": "Look up dictionary definitions, pronunciation, examples, and synonyms for an English word.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "word": { "type": "string", "description": "Single English word to define, e.g. 'ephemeral'" }
                    },
                    "required": ["word"]
                }
            }
        }));
    }

    tools
}

/// People-friendly activity pill text shown in the chat UI.
pub fn friendly_tool_label(name: &str, args: &Value, done: bool) -> String {
    match name {
        "web_search" | "search_reference" => {
            let q = args["query"].as_str().unwrap_or("the web").trim();
            if done {
                format!("Searched the web for \"{q}\"")
            } else {
                format!("Searching the web for \"{q}\"...")
            }
        }
        "get_latest_news" => {
            let t = args["topic"].as_str().unwrap_or("top stories").trim();
            if done {
                format!("Checked latest headlines on \"{t}\"")
            } else {
                format!("Checking latest news on \"{t}\"...")
            }
        }
        "read_webpage" => {
            if done {
                "Read linked webpage".into()
            } else {
                "Reading webpage...".into()
            }
        }
        "convert_currency" => {
            let from = args["from_currency"].as_str().unwrap_or("").to_uppercase();
            let to = args["to_currency"].as_str().unwrap_or("").to_uppercase();
            if done {
                format!("Checked live {from} → {to} exchange rate")
            } else {
                format!("Checking live {from} → {to} rate...")
            }
        }
        "convert_units" => {
            if done {
                "Converted measurement".into()
            } else {
                "Converting measurement...".into()
            }
        }
        "define_word" => {
            let w = args["word"].as_str().unwrap_or("word").trim();
            if done {
                format!("Looked up definition of \"{w}\"")
            } else {
                format!("Looking up \"{w}\"...")
            }
        }
        "manage_tasks" => match args["action"].as_str().unwrap_or("list") {
            "add" => {
                if done {
                    "Added to your task list".into()
                } else {
                    "Adding task...".into()
                }
            }
            "complete" => {
                if done {
                    "Checked off task".into()
                } else {
                    "Updating task list...".into()
                }
            }
            "delete" => {
                if done {
                    "Removed from task list".into()
                } else {
                    "Updating task list...".into()
                }
            }
            _ => {
                if done {
                    "Checked your task list".into()
                } else {
                    "Checking task list...".into()
                }
            }
        },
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
        "manage_notes" => match args["action"].as_str().unwrap_or("list") {
            "save" => {
                if done {
                    "Saved to your private notes".into()
                } else {
                    "Saving note...".into()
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
        "calculate_math" => run_math(args["expression"].as_str().unwrap_or("")),
        "convert_units" => {
            let val = args["value"]
                .as_f64()
                .or_else(|| args["value"].as_str().and_then(|s| s.parse::<f64>().ok()))
                .unwrap_or(0.0);
            let from = args["from_unit"].as_str().unwrap_or("");
            let to = args["to_unit"].as_str().unwrap_or("");
            run_unit_conversion(val, from, to)
        }
        "manage_tasks" => {
            let action = args["action"].as_str().unwrap_or("list");
            let task = args["task"].as_str().unwrap_or("");
            let category = args["category"].as_str().unwrap_or("general");
            run_tasks(app, action, task, category).await
        }
        "manage_notes" => {
            let action = args["action"].as_str().unwrap_or("list");
            let content = args["content"].as_str().unwrap_or("");
            run_notes(app, action, content).await
        }
        "web_search" | "search_reference" => {
            let query = args["query"].as_str().unwrap_or("");
            run_web_search(http, query).await
        }
        "get_latest_news" => {
            let topic = args["topic"].as_str().unwrap_or("");
            run_latest_news(http, topic).await
        }
        "read_webpage" => {
            let url = args["url"].as_str().unwrap_or("");
            run_read_webpage(http, url).await
        }
        "convert_currency" => {
            let amount = args["amount"]
                .as_f64()
                .or_else(|| args["amount"].as_str().and_then(|s| s.parse::<f64>().ok()))
                .unwrap_or(1.0);
            let from = args["from_currency"].as_str().unwrap_or("USD");
            let to = args["to_currency"].as_str().unwrap_or("EUR");
            run_currency_conversion(http, amount, from, to).await
        }
        "get_weather" => {
            let city = args["city"].as_str().unwrap_or("");
            run_weather(http, city).await
        }
        "define_word" => {
            let word = args["word"].as_str().unwrap_or("");
            run_define_word(http, word).await
        }
        other => json!({ "error": format!("Unknown tool: {other}") }).to_string(),
    }
}

// ---------------- 1. LIVE WEB SEARCH (DuckDuckGo HTML + Full Wikipedia Lead Extract) ----------------

pub async fn run_web_search(http: &reqwest::Client, query: &str) -> String {
    let trimmed = query.trim();
    if trimmed.is_empty() {
        return json!({ "error": "Search query is empty." }).to_string();
    }

    // Run DuckDuckGo HTML web search and Wikipedia full lead extract concurrently
    let (ddg_results, wiki_extract) =
        tokio::join!(fetch_duckduckgo_results(http, trimmed), fetch_wikipedia_extract(http, trimmed));

    if ddg_results.is_empty() && wiki_extract.is_none() {
        return json!({
            "query": trimmed,
            "error": "No live web results returned (check internet connection)."
        })
        .to_string();
    }

    json!({
        "query": trimmed,
        "wikipedia_detailed_summary": wiki_extract,
        "web_results": ddg_results
    })
    .to_string()
}

async fn fetch_duckduckgo_results(http: &reqwest::Client, query: &str) -> Vec<Value> {
    let url = format!("https://html.duckduckgo.com/html/?q={}", url_encode(query));
    let Ok(resp) = http
        .get(&url)
        .header(
            "User-Agent",
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
        )
        .header("Accept-Language", "en-US,en;q=0.9")
        .timeout(Duration::from_secs(7))
        .send()
        .await
    else {
        return Vec::new();
    };

    let Ok(html) = resp.text().await else {
        return Vec::new();
    };

    parse_ddg_html(&html, 5)
}

fn parse_ddg_html(html: &str, limit: usize) -> Vec<Value> {
    let mut results = Vec::new();
    let mut cursor = html;

    while results.len() < limit {
        let Some(a_idx) = cursor.find("result__a") else {
            break;
        };
        let after_class = &cursor[a_idx..];

        // Extract link title inside <a class="result__a" ...>...</a>
        let Some(tag_close) = after_class.find('>') else {
            break;
        };
        let after_open = &after_class[tag_close + 1..];
        let Some(end_a) = after_open.find("</a>") else {
            break;
        };
        let title = clean_html_text(&after_open[..end_a]);

        // Look ahead for the matching result__snippet before the next result__a
        let rest = &after_open[end_a + 4..];
        let next_result_boundary = rest.find("result__a").unwrap_or(rest.len());
        let block = &rest[..next_result_boundary];

        let mut snippet = String::new();
        if let Some(s_idx) = block.find("result__snippet") {
            let s_part = &block[s_idx..];
            if let Some(s_gt) = s_part.find('>') {
                let s_body = &s_part[s_gt + 1..];
                let s_end = s_body
                    .find("</a>")
                    .or_else(|| s_body.find("</div>"))
                    .or_else(|| s_body.find("</span>"))
                    .unwrap_or_else(|| s_body.len().min(420));
                snippet = clean_html_text(&s_body[..s_end]);
            }
        }

        if !title.is_empty() && !snippet.is_empty() {
            results.push(json!({
                "title": title,
                "snippet": snippet
            }));
        }

        cursor = rest;
    }

    results
}

/// Searches Wikipedia and fetches up to 2,200 characters of the top article's full plain-text
/// lead section (where exact release dates, cast lists, and key figures appear).
async fn fetch_wikipedia_extract(http: &reqwest::Client, query: &str) -> Option<Value> {
    let search_url = format!(
        "https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch={}&srlimit=2&utf8=1&format=json",
        url_encode(query)
    );

    let resp = http
        .get(&search_url)
        .timeout(Duration::from_secs(6))
        .send()
        .await
        .ok()?;
    let search_data: Value = resp.json().await.ok()?;
    let top_hit = search_data["query"]["search"].as_array()?.first()?;
    let title = top_hit["title"].as_str()?.trim();
    if title.is_empty() {
        return None;
    }

    let extract_url = format!(
        "https://en.wikipedia.org/w/api.php?action=query&prop=extracts&exintro=1&explaintext=1&exchars=2200&redirects=1&titles={}&format=json",
        url_encode(title)
    );

    let ext_resp = http
        .get(&extract_url)
        .timeout(Duration::from_secs(6))
        .send()
        .await
        .ok()?;
    let ext_json: Value = ext_resp.json().await.ok()?;
    let pages = ext_json["query"]["pages"].as_object()?;
    let (_, page_obj) = pages.iter().next()?;
    let extract_text = page_obj["extract"].as_str().unwrap_or("").trim();

    if extract_text.is_empty() {
        return None;
    }

    Some(json!({
        "title": page_obj["title"].as_str().unwrap_or(title),
        "summary": extract_text
    }))
}

// ---------------- 2. LATEST NEWS (Google News RSS) ----------------

async fn run_latest_news(http: &reqwest::Client, topic: &str) -> String {
    let trimmed = topic.trim();
    let feed_url = if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("top") {
        "https://news.google.com/rss?hl=en-US&gl=US&ceid=US:en".to_string()
    } else {
        format!(
            "https://news.google.com/rss/search?q={}&hl=en-US&gl=US&ceid=US:en",
            url_encode(trimmed)
        )
    };

    let Ok(resp) = http
        .get(&feed_url)
        .timeout(Duration::from_secs(7))
        .send()
        .await
    else {
        return json!({ "error": "Could not reach live news feed (computer may be offline)." })
            .to_string();
    };

    let Ok(xml) = resp.text().await else {
        return json!({ "error": "Could not read news feed response." }).to_string();
    };

    let mut headlines = Vec::new();
    let mut rest = xml.as_str();
    while headlines.len() < 7 {
        let Some(start) = rest.find("<item>") else {
            break;
        };
        let after_start = &rest[start + 6..];
        let Some(end) = after_start.find("</item>") else {
            break;
        };
        let item_xml = &after_start[..end];

        let title = extract_xml_tag(item_xml, "title");
        let pub_date = extract_xml_tag(item_xml, "pubDate");
        let source = extract_xml_tag(item_xml, "source");

        if !title.is_empty() {
            headlines.push(json!({
                "headline": clean_html_text(&title),
                "published": pub_date,
                "source": clean_html_text(&source)
            }));
        }
        rest = &after_start[end + 7..];
    }

    json!({
        "topic": if trimmed.is_empty() { "Top Headlines" } else { trimmed },
        "headlines": headlines
    })
    .to_string()
}

fn extract_xml_tag(xml: &str, tag: &str) -> String {
    let open_prefix = format!("<{tag}");
    let close_tag = format!("</{tag}>");
    let Some(start_idx) = xml.find(&open_prefix) else {
        return String::new();
    };
    let after_open = &xml[start_idx + open_prefix.len()..];
    let Some(gt_idx) = after_open.find('>') else {
        return String::new();
    };
    let content_start = &after_open[gt_idx + 1..];
    let Some(end_idx) = content_start.find(&close_tag) else {
        return String::new();
    };
    content_start[..end_idx]
        .trim()
        .trim_start_matches("<![CDATA[")
        .trim_end_matches("]]>")
        .to_string()
}

// ---------------- 3. READ ANY LINKED WEBPAGE ----------------

async fn run_read_webpage(http: &reqwest::Client, url: &str) -> String {
    let trimmed = url.trim();
    if !(trimmed.starts_with("http://") || trimmed.starts_with("https://")) {
        return json!({ "error": "Please provide a full http:// or https:// URL." }).to_string();
    }

    let Ok(resp) = http
        .get(trimmed)
        .header(
            "User-Agent",
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36",
        )
        .timeout(Duration::from_secs(8))
        .send()
        .await
    else {
        return json!({ "error": "Could not open that webpage." }).to_string();
    };

    let Ok(raw_html) = resp.text().await else {
        return json!({ "error": "Could not read webpage text." }).to_string();
    };

    let without_scripts = remove_tag_blocks(&raw_html, "script");
    let without_styles = remove_tag_blocks(&without_scripts, "style");
    let plain = clean_html_text(&without_styles);
    let excerpt: String = plain.chars().take(3500).collect();

    json!({
        "url": trimmed,
        "content_excerpt": excerpt
    })
    .to_string()
}

fn remove_tag_blocks(html: &str, tag: &str) -> String {
    let mut out = String::with_capacity(html.len());
    let lower = html.to_lowercase();
    let open_pat = format!("<{tag}");
    let close_pat = format!("</{tag}>");
    let mut pos = 0;

    while let Some(rel_start) = lower[pos..].find(&open_pat) {
        let abs_start = pos + rel_start;
        out.push_str(&html[pos..abs_start]);
        if let Some(rel_end) = lower[abs_start..].find(&close_pat) {
            pos = abs_start + rel_end + close_pat.len();
        } else {
            pos = html.len();
            break;
        }
    }
    if pos < html.len() {
        out.push_str(&html[pos..]);
    }
    out
}

// ---------------- 4. LIVE CURRENCY EXCHANGE (Frankfurter v2) ----------------

async fn run_currency_conversion(
    http: &reqwest::Client,
    amount: f64,
    from_raw: &str,
    to_raw: &str,
) -> String {
    let from = normalize_currency_code(from_raw);
    let to = normalize_currency_code(to_raw);

    if from == to {
        return json!({
            "amount": amount,
            "from": from,
            "to": to,
            "rate": 1.0,
            "converted_amount": format!("{amount:.2} {to}")
        })
        .to_string();
    }

    let url = format!(
        "https://api.frankfurter.dev/v2/rate/{}/{}",
        from.to_lowercase(),
        to.to_lowercase()
    );

    let Ok(resp) = http.get(&url).timeout(Duration::from_secs(6)).send().await else {
        return json!({ "error": "Currency service unreachable right now (check Wi-Fi)." })
            .to_string();
    };

    if !resp.status().is_success() {
        return json!({
            "error": format!("Unsupported currency code ({from} or {to}). Use 3-letter ISO codes like USD, INR, EUR, GBP, JPY.")
        })
        .to_string();
    }

    let Ok(data) = resp.json::<Value>().await else {
        return json!({ "error": "Could not parse exchange rate response." }).to_string();
    };

    let Some(rate) = data["rate"].as_f64() else {
        return json!({ "error": "Exchange rate missing in response." }).to_string();
    };
    let converted = amount * rate;
    let date = data["date"].as_str().unwrap_or("latest");

    json!({
        "amount": amount,
        "from_currency": from,
        "to_currency": to,
        "exchange_rate": rate,
        "converted_amount": format!("{converted:.2} {to}"),
        "reference_date": date
    })
    .to_string()
}

fn normalize_currency_code(input: &str) -> String {
    match input.trim().to_lowercase().as_str() {
        "$" | "dollar" | "dollars" | "us dollar" | "usd" => "USD".into(),
        "₹" | "rs" | "inr" | "rupee" | "rupees" => "INR".into(),
        "€" | "euro" | "euros" | "eur" => "EUR".into(),
        "£" | "pound" | "pounds" | "gbp" => "GBP".into(),
        "¥" | "yen" | "jpy" => "JPY".into(),
        other => other.to_uppercase(),
    }
}

// ---------------- 5. OFFLINE EVERYDAY UNIT CONVERTER ----------------

fn run_unit_conversion(value: f64, from_raw: &str, to_raw: &str) -> String {
    let from = canonical_unit(from_raw);
    let to = canonical_unit(to_raw);

    // Temperature
    if matches!(from, "c" | "f" | "k") && matches!(to, "c" | "f" | "k") {
        let celsius = match from {
            "c" => value,
            "f" => (value - 32.0) * 5.0 / 9.0,
            "k" => value - 273.15,
            _ => value,
        };
        let out = match to {
            "c" => celsius,
            "f" => celsius * 9.0 / 5.0 + 32.0,
            "k" => celsius + 273.15,
            _ => celsius,
        };
        return json!({
            "input": format!("{value} {}", from.to_uppercase()),
            "converted": format!("{out:.2} {}", to.to_uppercase())
        })
        .to_string();
    }

    // Length (base: meters), Weight (base: grams), Volume (base: ml), Speed (base: km/h)
    let factor = |u: &str| -> Option<(&'static str, f64)> {
        match u {
            "m" => Some(("length", 1.0)),
            "km" => Some(("length", 1000.0)),
            "cm" => Some(("length", 0.01)),
            "mm" => Some(("length", 0.001)),
            "mi" => Some(("length", 1609.344)),
            "yd" => Some(("length", 0.9144)),
            "ft" => Some(("length", 0.3048)),
            "in" => Some(("length", 0.0254)),

            "g" => Some(("weight", 1.0)),
            "kg" => Some(("weight", 1000.0)),
            "mg" => Some(("weight", 0.001)),
            "lb" => Some(("weight", 453.59237)),
            "oz" => Some(("weight", 28.349523)),

            "ml" => Some(("volume", 1.0)),
            "l" => Some(("volume", 1000.0)),
            "gal" => Some(("volume", 3785.4118)),
            "cup" => Some(("volume", 236.58824)),
            "tbsp" => Some(("volume", 14.786765)),
            "tsp" => Some(("volume", 4.9289216)),
            "fl_oz" => Some(("volume", 29.57353)),

            "kmh" => Some(("speed", 1.0)),
            "mph" => Some(("speed", 1.609344)),
            "ms" => Some(("speed", 3.6)),
            _ => None,
        }
    };

    match (factor(from), factor(to)) {
        (Some((cat_a, f_a)), Some((cat_b, f_b))) if cat_a == cat_b => {
            let result = (value * f_a) / f_b;
            json!({
                "input": format!("{value} {from_raw}"),
                "result": format!("{result:.4}").trim_end_matches('0').trim_end_matches('.').to_string(),
                "unit": to_raw
            })
            .to_string()
        }
        _ => json!({
            "error": format!("Cannot convert between '{from_raw}' and '{to_raw}'. Check unit names.")
        })
        .to_string(),
    }
}

fn canonical_unit(raw: &str) -> &'static str {
    match raw.trim().to_lowercase().replace('°', "").as_str() {
        "c" | "celsius" | "centigrade" => "c",
        "f" | "fahrenheit" => "f",
        "k" | "kelvin" => "k",
        "km" | "kilometer" | "kilometers" | "kilometre" | "kilometres" => "km",
        "m" | "meter" | "meters" | "metre" | "metres" => "m",
        "cm" | "centimeter" | "centimeters" => "cm",
        "mm" | "millimeter" | "millimeters" => "mm",
        "mi" | "mile" | "miles" => "mi",
        "yd" | "yard" | "yards" => "yd",
        "ft" | "foot" | "feet" => "ft",
        "in" | "inch" | "inches" => "in",
        "kg" | "kilogram" | "kilograms" | "kilo" | "kilos" => "kg",
        "g" | "gram" | "grams" => "g",
        "mg" | "milligram" | "milligrams" => "mg",
        "lb" | "lbs" | "pound" | "pounds" => "lb",
        "oz" | "ounce" | "ounces" => "oz",
        "l" | "liter" | "liters" | "litre" | "litres" => "l",
        "ml" | "milliliter" | "milliliters" => "ml",
        "gal" | "gallon" | "gallons" => "gal",
        "cup" | "cups" => "cup",
        "tbsp" | "tablespoon" | "tablespoons" => "tbsp",
        "tsp" | "teaspoon" | "teaspoons" => "tsp",
        "fl_oz" | "fl oz" | "fluid ounce" | "fluid ounces" => "fl_oz",
        "kmh" | "km/h" | "kph" => "kmh",
        "mph" | "mi/h" => "mph",
        "ms" | "m/s" => "ms",
        _ => "unknown",
    }
}

// ---------------- 6. ENGLISH DICTIONARY & SYNONYMS ----------------

async fn run_define_word(http: &reqwest::Client, word: &str) -> String {
    let clean = word.trim().to_lowercase();
    if clean.is_empty() {
        return json!({ "error": "Word is empty." }).to_string();
    }

    let url = format!(
        "https://api.dictionaryapi.dev/api/v2/entries/en/{}",
        url_encode(&clean)
    );

    let Ok(resp) = http.get(&url).timeout(Duration::from_secs(6)).send().await else {
        return json!({ "error": "Dictionary lookup unavailable offline." }).to_string();
    };

    let Ok(data) = resp.json::<Value>().await else {
        return json!({ "error": "Could not parse dictionary response." }).to_string();
    };

    let Some(entry) = data.as_array().and_then(|a| a.first()) else {
        return json!({ "error": format!("No dictionary entry found for '{clean}'.") }).to_string();
    };

    let phonetic = entry["phonetic"].as_str().unwrap_or("");
    let mut meanings_summary = Vec::new();

    if let Some(meanings) = entry["meanings"].as_array() {
        for m in meanings.iter().take(3) {
            let pos = m["partOfSpeech"].as_str().unwrap_or("");
            let defs: Vec<Value> = m["definitions"]
                .as_array()
                .map(|arr| {
                    arr.iter()
                        .take(2)
                        .map(|d| {
                            json!({
                                "definition": d["definition"].as_str().unwrap_or(""),
                                "example": d["example"].as_str().unwrap_or("")
                            })
                        })
                        .collect()
                })
                .unwrap_or_default();
            let synonyms: Vec<&str> = m["synonyms"]
                .as_array()
                .map(|arr| arr.iter().filter_map(|s| s.as_str()).take(5).collect())
                .unwrap_or_default();

            meanings_summary.push(json!({
                "part_of_speech": pos,
                "definitions": defs,
                "synonyms": synonyms
            }));
        }
    }

    json!({
        "word": clean,
        "pronunciation": phonetic,
        "meanings": meanings_summary
    })
    .to_string()
}

// ---------------- 7. PRIVATE TO-DO & SHOPPING CHECKLIST ----------------

fn tasks_file_path(app: &AppHandle) -> Result<PathBuf, String> {
    let base = app
        .path()
        .app_local_data_dir()
        .map_err(|e| format!("Cannot access app data folder: {e}"))?;
    Ok(base.join("assistant_tasks.json"))
}

async fn run_tasks(app: &AppHandle, action: &str, task_text: &str, category: &str) -> String {
    let Ok(path) = tasks_file_path(app) else {
        return json!({ "error": "Could not access local tasks storage." }).to_string();
    };
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent).await;
    }

    let mut items: Vec<TodoItem> = if let Ok(raw) = fs::read_to_string(&path).await {
        serde_json::from_str(&raw).unwrap_or_default()
    } else {
        Vec::new()
    };

    let trimmed = task_text.trim();
    let cat = if category.trim().is_empty() {
        "general"
    } else {
        category.trim()
    };

    match action {
        "add" => {
            if trimmed.is_empty() {
                return json!({ "error": "Task description cannot be empty." }).to_string();
            }
            let next_id = items.last().map(|t| t.id + 1).unwrap_or(1);
            let item = TodoItem {
                id: next_id,
                task: trimmed.to_string(),
                category: cat.to_lowercase(),
                completed: false,
                created_at: Local::now().format("%Y-%m-%d %I:%M %p").to_string(),
            };
            items.push(item.clone());
            if let Ok(s) = serde_json::to_string_pretty(&items) {
                let _ = fs::write(&path, s).await;
            }
            json!({ "status": "added", "item": item }).to_string()
        }
        "complete" => {
            let needle = trimmed.to_lowercase();
            let mut matched = 0usize;
            for item in &mut items {
                if !item.completed
                    && (item.id.to_string() == needle || item.task.to_lowercase().contains(&needle))
                {
                    item.completed = true;
                    matched += 1;
                }
            }
            if let Ok(s) = serde_json::to_string_pretty(&items) {
                let _ = fs::write(&path, s).await;
            }
            json!({ "status": "completed", "updated_count": matched }).to_string()
        }
        "delete" => {
            let before = items.len();
            let needle = trimmed.to_lowercase();
            items.retain(|t| {
                t.id.to_string() != needle && !t.task.to_lowercase().contains(&needle)
            });
            let removed = before.saturating_sub(items.len());
            if let Ok(s) = serde_json::to_string_pretty(&items) {
                let _ = fs::write(&path, s).await;
            }
            json!({ "status": "deleted", "removed_count": removed }).to_string()
        }
        _ => {
            let pending: Vec<&TodoItem> = items.iter().filter(|t| !t.completed).collect();
            let completed: Vec<&TodoItem> = items.iter().filter(|t| t.completed).collect();
            json!({
                "pending_count": pending.len(),
                "pending_tasks": pending,
                "completed_tasks": completed
            })
            .to_string()
        }
    }
}

// ---------------- 8. CLOCK, NOTES, WEATHER & MATH ----------------

fn run_datetime() -> String {
    let local = Local::now();
    let utc = Utc::now();
    json!({
        "local_date": local.format("%A, %B %d, %Y").to_string(),
        "iso_date": local.format("%Y-%m-%d").to_string(),
        "day_of_week": local.format("%A").to_string(),
        "local_time_12h": local.format("%I:%M %p").to_string(),
        "timezone_offset": local.format("%:z").to_string(),
        "utc_timestamp": utc.to_rfc3339()
    })
    .to_string()
}

fn notes_file_path(app: &AppHandle) -> Result<PathBuf, String> {
    let base = app
        .path()
        .app_local_data_dir()
        .map_err(|e| format!("Cannot access app data folder: {e}"))?;
    Ok(base.join("assistant_notes.json"))
}

async fn run_notes(app: &AppHandle, action: &str, content: &str) -> String {
    let Ok(path) = notes_file_path(app) else {
        return json!({ "error": "Could not access local notes storage." }).to_string();
    };
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent).await;
    }

    let mut notes: Vec<SavedNote> = if let Ok(text) = fs::read_to_string(&path).await {
        serde_json::from_str(&text).unwrap_or_default()
    } else {
        Vec::new()
    };
    let trimmed = content.trim();

    match action {
        "save" => {
            if trimmed.is_empty() {
                return json!({ "error": "Note content cannot be empty." }).to_string();
            }
            let next_id = notes.last().map(|n| n.id + 1).unwrap_or(1);
            let note = SavedNote {
                id: next_id,
                content: trimmed.to_string(),
                saved_at: Local::now().format("%Y-%m-%d %I:%M %p").to_string(),
            };
            notes.push(note.clone());
            if let Ok(serialized) = serde_json::to_string_pretty(&notes) {
                let _ = fs::write(&path, serialized).await;
            }
            json!({ "status": "saved", "note": note }).to_string()
        }
        "delete" => {
            let before = notes.len();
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
            json!({ "count": filtered.len(), "notes": filtered }).to_string()
        }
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
        return json!({ "error": "Weather lookup unavailable offline." }).to_string();
    };
    let Ok(geo_json) = geo_resp.json::<Value>().await else {
        return json!({ "error": "Could not read location response." }).to_string();
    };
    let Some(place) = geo_json["results"].as_array().and_then(|arr| arr.first()) else {
        return json!({ "error": format!("Location '{trimmed}' not found.") }).to_string();
    };

    let lat = place["latitude"].as_f64().unwrap_or(0.0);
    let lon = place["longitude"].as_f64().unwrap_or(0.0);
    let name = place["name"].as_str().unwrap_or(trimmed);
    let country = place["country"].as_str().unwrap_or("");

    let wx_url = format!(
        "https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}&current=temperature_2m,apparent_temperature,relative_humidity_2m,wind_speed_10m,weather_code&daily=temperature_2m_max,temperature_2m_min&forecast_days=1&timezone=auto"
    );
    let Ok(wx_resp) = http.get(&wx_url).timeout(Duration::from_secs(6)).send().await else {
        return json!({ "error": "Could not reach forecast service." }).to_string();
    };
    let Ok(wx_json) = wx_resp.json::<Value>().await else {
        return json!({ "error": "Invalid weather data." }).to_string();
    };

    let cur = &wx_json["current"];
    let temp_c = cur["temperature_2m"].as_f64().unwrap_or(0.0);
    let temp_f = temp_c * 9.0 / 5.0 + 32.0;
    let high_c = wx_json["daily"]["temperature_2m_max"][0].as_f64().unwrap_or(temp_c);
    let low_c = wx_json["daily"]["temperature_2m_min"][0].as_f64().unwrap_or(temp_c);
    let code = cur["weather_code"].as_i64().unwrap_or(-1);

    json!({
        "location": format!("{name}, {country}"),
        "condition": describe_wmo_code(code),
        "temperature": format!("{temp_c:.1} °C ({temp_f:.1} °F)"),
        "today_high_low_celsius": format!("High {high_c:.1} °C / Low {low_c:.1} °C"),
        "humidity_percent": cur["relative_humidity_2m"].as_i64().unwrap_or(0),
        "wind_kmh": cur["wind_speed_10m"].as_f64().unwrap_or(0.0)
    })
    .to_string()
}

fn describe_wmo_code(code: i64) -> &'static str {
    match code {
        0 => "Clear sky",
        1 => "Mainly clear",
        2 => "Partly cloudy",
        3 => "Overcast",
        45 | 48 => "Foggy",
        51..=57 => "Drizzle",
        61..=67 => "Rain",
        71..=77 => "Snow",
        80..=82 => "Rain showers",
        95..=99 => "Thunderstorm",
        _ => "Mixed conditions",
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

fn clean_html_text(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut inside_tag = false;
    for ch in input.chars() {
        match ch {
            '<' => inside_tag = true,
            '>' => {
                inside_tag = false;
                out.push(' ');
            }
            _ if !inside_tag => out.push(ch),
            _ => {}
        }
    }
    let decoded = out
        .replace("&quot;", "\"")
        .replace("&amp;", "&")
        .replace("&#x27;", "'")
        .replace("&#39;", "'")
        .replace("&#039;", "'")
        .replace("&apos;", "'")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&nbsp;", " ");

    decoded.split_whitespace().collect::<Vec<_>>().join(" ")
}

// --- Recursive-descent math evaluator ---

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
                format!("{value:.6}")
                    .trim_end_matches('0')
                    .trim_end_matches('.')
                    .to_string()
            };
            json!({
                "expression": raw_expr,
                "result": formatted,
                "rounded_two_decimals": format!("{value:.2}")
            })
            .to_string()
        }
        Err(err) => json!({ "expression": raw_expr, "error": err }).to_string(),
    }
}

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
        return Err("Result is undefined.".into());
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
            Ok(base.powf(self.parse_power()?))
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
            return Err("Unexpected end of expression.".into());
        };
        if ch == '(' {
            self.pos += 1;
            let val = self.parse_expr()?;
            if self.peek() != Some(')') {
                return Err("Missing ')'.".into());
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
                        return Err(format!("Missing ')' after {func}"));
                    }
                    self.pos += 1;
                    match func {
                        "sqrt" => Ok(arg.sqrt()),
                        "abs" => Ok(arg.abs()),
                        "round" => Ok(arg.round()),
                        "floor" => Ok(arg.floor()),
                        "ceil" => Ok(arg.ceil()),
                        _ => Err(format!("Unsupported function '{func}'")),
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
            let s: String = self.chars[start..self.pos].iter().collect();
            return s.parse::<f64>().map_err(|_| format!("Invalid number '{s}'"));
        }
        Err(format!("Unexpected token '{ch}'"))
    }
}
