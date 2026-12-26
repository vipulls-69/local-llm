use chrono::{Datelike, Local, NaiveDate, Utc};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeSet;
use std::path::PathBuf;
use std::time::Duration;
use tauri::{AppHandle, Manager};
use tokio::fs;

#[derive(Clone, Debug)]
pub struct ResearchBlock {
    pub topic: String,
    pub query: String,
    pub summary: String,
}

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

/// Builds messages[0] (system) with the live clock, multi-turn pronoun continuity rules,
/// and compact plain-text reference context carried across the current conversation.
pub fn build_system_prompt(
    allow_online: bool,
    active_topic: Option<&str>,
    research_blocks: &[ResearchBlock],
) -> String {
    let now = Local::now();
    let today_human = now.format("%A, %B %d, %Y").to_string();
    let today_iso = now.format("%Y-%m-%d").to_string();
    let time_now = now.format("%I:%M %p (%:z)").to_string();

    let topic_hint = match active_topic {
        Some(t) if !t.trim().is_empty() => format!(
            "Current conversation topic from recent turns: \"{t}\". If the user says 'it', 'that', 'this', 'they', 'he', 'she', or asks a short follow-up like 'tell me more', 'who directed it', or 'what about PC?', answer specifically about \"{t}\" unless they clearly introduce a new subject."
        ),
        _ => "Track the subject across previous messages so follow-up pronouns ('it', 'that', 'they', 'tell me more') connect seamlessly to what was just discussed.".to_string(),
    };

    let online_rules = if allow_online {
        "- LIVE LOOKUPS: When the user asks about a new factual topic, movie, game, release date, person, product, or news story not already covered in the verified reference notes below, call `web_search` (or `get_latest_news`). When calling `web_search` on a follow-up, include the full topic name instead of pronouns like 'it'.\n\
- Call `read_webpage` for pasted links, `convert_currency` for exchange rates, `define_word` for dictionary definitions, and `get_weather` for city weather."
    } else {
        "- Web lookup is currently OFF. Use conversation history and offline tools, and mention if live web confirmation needs Web Lookup turned on."
    };

    let mut prompt = format!(
        "You are a warm, natural, everyday personal assistant running privately on the user's computer.\n\
PRESENT-DAY CLOCK: Today is {today_human} ({today_iso}), local time {time_now}.\n\
CONVERSATION CONTINUITY:\n\
- You are having a continuous multi-turn human conversation. Read the prior user and assistant messages carefully before replying.\n\
- {topic_hint}\n\
- Do not repeat your entire previous answer when the user asks for more information — build naturally on what you already told them.\n\
PRESENT-DAY TENSE RULE:\n\
- Any date earlier than {today_iso} (including earlier dates in {}) is ALREADY IN THE PAST. When timeline notes mark a date as IN THE PAST, use past tense ('launched on', 'was released on') rather than copying old pre-release 'will launch' phrasing.\n\
- Only use future tense for dates strictly after {today_iso}.\n\
EVERYDAY TOOLS & STYLE:\n\
- Write in plain, friendly language without mentioning internal tool names, JSON, or system instructions.\n\
- Call `calculate_math` for arithmetic/percentages, `convert_units` for measurements, `manage_tasks` for checklists, and `manage_notes` for personal reminders.\n\
{online_rules}",
        now.year()
    );

    if !research_blocks.is_empty() {
        prompt.push_str("\n\n=== VERIFIED REFERENCE FACTS FOR THIS CONVERSATION ===\n");
        prompt.push_str("Use these verified facts (and exact dates) when answering questions or follow-ups on these topics:\n");
        for (i, block) in research_blocks.iter().enumerate() {
            prompt.push_str(&format!(
                "\n--- Reference {} (Topic: {} | Query: {}) ---\n{}\n",
                i + 1,
                block.topic,
                block.query,
                block.summary
            ));
        }
    }

    prompt
}

// ---------------- CONVERSATION TOPIC TRACKING & FOLLOW-UP RESOLUTION ----------------

/// Infers the active subject of the conversation by walking user messages from newest to oldest,
/// skipping purely referential follow-ups ("tell me more about it") to find the anchor subject.
pub fn infer_active_topic(
    messages: &[crate::ChatMessage],
    fallback_topic: Option<&str>,
) -> Option<String> {
    let user_msgs: Vec<&str> = messages
        .iter()
        .filter(|m| m.role == "user")
        .map(|m| m.content.trim())
        .filter(|s| !s.is_empty())
        .collect();

    if user_msgs.is_empty() {
        return fallback_topic.map(|s| s.to_string());
    }

    // Check latest user message first: if it introduces a standalone topic WITHOUT referential pronouns,
    // update the active topic to the new subject.
    let latest = user_msgs[user_msgs.len() - 1];
    if !has_referential_pronoun(latest) && !is_pure_continuation_phrase(latest) {
        if let Some(candidate) = extract_topic_phrase(latest) {
            if has_named_entity_cue(latest) || user_msgs.len() == 1 || !starts_with_followup_cue(latest) {
                return Some(candidate);
            }
        }
    }

    // Otherwise walk prior user turns from most recent backward to find the anchor subject
    for &msg in user_msgs[..user_msgs.len() - 1].iter().rev() {
        if has_referential_pronoun(msg) || is_pure_continuation_phrase(msg) {
            continue;
        }
        if let Some(candidate) = extract_topic_phrase(msg) {
            return Some(candidate);
        }
    }

    fallback_topic.map(|s| s.to_string())
}

/// Decides whether to run a proactive web search before calling llama-server, and if so,
/// resolves follow-up pronouns ("When did it release on PC?") using `active_topic`.
pub fn plan_proactive_web_query(
    last_user_text: &str,
    has_prior_turns: bool,
    active_topic: Option<&str>,
    existing_research: &[ResearchBlock],
) -> Option<String> {
    let trimmed = last_user_text.trim();
    if trimmed.len() < 3 || trimmed.len() > 280 {
        return None;
    }
    let lower = trimmed.to_lowercase();

    // 1. Never web-search conversational edits, formatting requests, greetings, or local tool intents
    let non_web_starts = [
        "hi",
        "hello",
        "hey",
        "thanks",
        "thank you",
        "ok",
        "okay",
        "got it",
        "cool",
        "great",
        "nice",
        "good morning",
        "good afternoon",
        "good evening",
        "my name is",
        "remember ",
        "save a note",
        "add to my ",
        "check my notes",
        "show my notes",
        "show my tasks",
        "my todo",
        "my to-do",
        "my shopping",
        "my notes",
        "split ",
        "calculate ",
        "convert ",
        "what time",
        "what's the time",
        "what is today's date",
        "what day is today",
        "weather in ",
        "what's the weather",
        "what is the weather",
        "rewrite ",
        "rephrase ",
        "translate ",
        "summarize what you",
        "summarize this:",
        "make it shorter",
        "make it longer",
        "make that ",
        "keep it ",
        "explain that simply",
        "explain it simply",
        "in bullet points",
        "give me bullet",
        "fix my grammar",
        "write an email",
        "write a ",
        "draft a ",
    ];
    if non_web_starts
        .iter()
        .any(|p| lower == *p || lower.starts_with(p))
    {
        return None;
    }
    if lower.contains("http://") || lower.contains("https://") {
        return None;
    }

    let is_referential = has_prior_turns
        && active_topic.is_some()
        && (has_referential_pronoun(trimmed)
            || is_pure_continuation_phrase(trimmed)
            || (!has_named_entity_cue(trimmed) && starts_with_followup_cue(trimmed)));

    // 2. Handle pure "tell me more about it" / "elaborate" follow-ups:
    // If we ALREADY have cached research for `active_topic`, skip redundant network fetches
    // so the model answers immediately from the cached facts + conversation history.
    // If we don't have research for `active_topic` yet, fetch `active_topic` directly (never "more about it").
    if is_referential && is_pure_continuation_phrase(trimmed) {
        let topic = active_topic?;
        let already_cached = existing_research
            .iter()
            .any(|b| b.topic.eq_ignore_ascii_case(topic));
        return if already_cached {
            None
        } else {
            Some(topic.to_string())
        };
    }

    // 3. Focused factual/recency triggers (no greedy "did ", "has ", or bare "when ")
    let web_triggers = [
        "launch",
        "launched",
        "release",
        "released",
        "coming out",
        "came out",
        "come out",
        "out yet",
        "out now",
        "out on ",
        "delayed",
        "announced",
        "when does ",
        "when did ",
        "when was ",
        "when is ",
        "box office",
        "cast of",
        "who directed",
        "director of",
        "trailer",
        "gameplay",
        "gta",
        "ps5",
        "xbox",
        "nintendo",
        "switch 2",
        "movie",
        "film",
        "episode",
        "season ",
        "album",
        "iphone",
        "macbook",
        "latest ",
        "news",
        "update on",
        "current price",
        "stock price",
        "who won",
        "winner",
        "game awards",
        "score of",
        "who is the ceo",
        "who is the president",
        "who is the prime minister",
        "tell me about ",
        "more info on ",
        "what happened to ",
        "what happened in ",
        "specs of ",
        "review of ",
        "look up ",
        "search for ",
    ];

    let matched_trigger = web_triggers.iter().any(|kw| lower.contains(kw));
    let has_entity = has_named_entity_cue(trimmed);
    let question_like = trimmed.ends_with('?')
        || [
            "what ", "who ", "where ", "when ", "which ", "is ", "are ", "was ", "did ", "has ",
        ]
        .iter()
        .any(|q| lower.starts_with(q));

    if !matched_trigger && !(question_like && (has_entity || is_referential)) {
        return None;
    }

    let cleaned_question = strip_conversational_lead(trimmed);

    // 4. If this turn refers to the active topic ("When did it release on PC?", "Who directed it?"),
    // anchor the search query with `active_topic` and remove dangling pronouns.
    if is_referential {
        if let Some(topic) = active_topic {
            let aspect = strip_referential_pronouns(&cleaned_question);
            let combined = if aspect.is_empty() {
                topic.to_string()
            } else if aspect.to_lowercase().contains(&topic.to_lowercase()) {
                aspect
            } else {
                format!("{topic} {aspect}")
            };
            return Some(combined);
        }
    }

    if cleaned_question.len() >= 2 {
        Some(cleaned_question)
    } else {
        None
    }
}

/// Ensures model-initiated `web_search` tool calls also resolve pronouns ("its cast" -> "Avengers Doomsday cast").
pub fn contextualize_tool_query(raw_query: &str, active_topic: Option<&str>) -> String {
    let trimmed = raw_query.trim();
    let Some(topic) = active_topic else {
        return trimmed.to_string();
    };
    if trimmed.to_lowercase().contains(&topic.to_lowercase()) {
        return trimmed.to_string();
    }
    if has_referential_pronoun(trimmed) || is_pure_continuation_phrase(trimmed) || trimmed.split_whitespace().count() <= 2 && !has_named_entity_cue(trimmed) {
        let aspect = strip_referential_pronouns(trimmed);
        if aspect.is_empty() {
            topic.to_string()
        } else {
            format!("{topic} {aspect}")
        }
    } else {
        trimmed.to_string()
    }
}

fn has_referential_pronoun(text: &str) -> bool {
    let referentials = [
        "it", "its", "it's", "that", "this", "these", "those", "they", "them", "their", "theirs",
        "he", "him", "his", "she", "her", "hers", "there",
    ];
    text.split(|c: char| !c.is_alphanumeric() && c != '\'')
        .filter(|w| !w.is_empty())
        .any(|w| referentials.iter().any(|r| w.eq_ignore_ascii_case(r)))
}

fn starts_with_followup_cue(text: &str) -> bool {
    let lower = text.trim().to_lowercase();
    let cues = [
        "and ",
        "also ",
        "but ",
        "so ",
        "what about ",
        "how about ",
        "what else",
        "who else",
        "where else",
        "who is the ",
        "what is the ",
        "when is the ",
        "when did the ",
        "who directed",
        "how much ",
        "why did ",
        "why was ",
        "is there ",
    ];
    cues.iter().any(|c| lower.starts_with(c))
}

fn is_pure_continuation_phrase(text: &str) -> bool {
    let filler = [
        "tell", "me", "more", "about", "it", "its", "that", "this", "them", "him", "her", "info",
        "information", "details", "detail", "please", "can", "could", "you", "give", "share",
        "explain", "elaborate", "further", "on", "go", "continue", "what", "else", "anything",
        "other", "things", "know", "some",
    ];
    let remaining: Vec<&str> = text
        .split(|c: char| !c.is_alphanumeric() && c != '\'')
        .filter(|w| !w.is_empty())
        .filter(|w| !filler.iter().any(|f| w.eq_ignore_ascii_case(f)))
        .collect();
    remaining.is_empty()
}

fn has_named_entity_cue(text: &str) -> bool {
    text.split_whitespace().enumerate().any(|(idx, w)| {
        let clean = w.trim_matches(|c: char| !c.is_alphanumeric());
        if clean.is_empty() {
            return false;
        }
        let is_year = clean.len() == 4
            && clean.bytes().all(|b| b.is_ascii_digit())
            && (clean.starts_with("202") || clean.starts_with("203"));
        let is_acronym = clean.len() >= 2
            && clean.chars().filter(|c| c.is_ascii_alphabetic()).count() >= 2
            && clean
                .chars()
                .filter(|c| c.is_ascii_alphabetic())
                .all(|c| c.is_ascii_uppercase());
        let is_proper_after_first = idx > 0
            && clean
                .chars()
                .next()
                .map(|c| c.is_ascii_uppercase())
                .unwrap_or(false);
        let has_digit_model = clean.chars().any(|c| c.is_ascii_digit()) && idx > 0;
        is_year || is_acronym || is_proper_after_first || has_digit_model
    })
}

fn strip_conversational_lead(text: &str) -> String {
    let mut s = text
        .trim()
        .trim_matches(|c: char| matches!(c, '?' | '.' | '!'))
        .trim()
        .to_string();

    let prefixes = [
        "can you tell me more about ",
        "can you tell me about ",
        "could you tell me about ",
        "please tell me about ",
        "tell me more about ",
        "tell me about ",
        "give me more information about ",
        "give me information about ",
        "what can you tell me about ",
        "can you look up ",
        "please look up ",
        "look up ",
        "search for ",
        "what about ",
        "how about ",
        "do you know when ",
        "do you know ",
    ];

    for p in prefixes {
        if s.len() >= p.len() && s.is_char_boundary(p.len()) && s[..p.len()].eq_ignore_ascii_case(p)
        {
            s = s[p.len()..].trim().to_string();
            break;
        }
    }
    s
}

fn strip_referential_pronouns(text: &str) -> String {
    let drop_words = [
        "it", "its", "it's", "that", "this", "these", "those", "they", "them", "their", "he",
        "him", "his", "she", "her", "also", "too",
    ];
    text.split_whitespace()
        .map(|w| w.trim_matches(|c: char| matches!(c, '?' | '.' | '!' | ',')))
        .filter(|w| !w.is_empty())
        .filter(|w| !drop_words.iter().any(|d| w.eq_ignore_ascii_case(d)))
        .collect::<Vec<_>>()
        .join(" ")
}

/// Extracts a clean topic phrase from a user turn (works for both capitalized and all-lowercase typing).
pub fn extract_topic_phrase(raw_text: &str) -> Option<String> {
    let stripped = strip_conversational_lead(raw_text);
    let entity = extract_wikipedia_entity_query(&stripped);
    let cleaned = strip_referential_pronouns(&entity);
    let word_count = cleaned.split_whitespace().count();
    if cleaned.len() >= 2 && (1..=8).contains(&word_count) {
        Some(cleaned)
    } else {
        None
    }
}

fn extract_wikipedia_entity_query(raw_query: &str) -> String {
    let stopwords = [
        "when", "what", "who", "where", "which", "how", "why", "did", "does", "do", "was", "were",
        "is", "are", "has", "have", "had", "will", "would", "can", "could", "launch", "launched",
        "launches", "launching", "release", "released", "releases", "releasing", "date", "time",
        "come", "came", "coming", "out", "yet", "now", "already", "happen", "happened", "tell",
        "me", "more", "info", "information", "details", "about", "the", "a", "an", "in", "on",
        "for", "of", "to", "its", "exact", "official", "theaters", "theatres", "console",
        "consoles", "latest", "status", "update", "please", "and",
    ];

    let kept: Vec<&str> = raw_query
        .split_whitespace()
        .map(|w| w.trim_matches(|c: char| matches!(c, '?' | '.' | '!' | ',' | '"' | '\'')))
        .filter(|w| !w.is_empty())
        .filter(|w| !stopwords.iter().any(|sw| w.eq_ignore_ascii_case(sw)))
        .collect();

    let joined = kept.join(" ");
    if joined.len() >= 2 {
        joined
    } else {
        raw_query.trim().to_string()
    }
}

// ---------------- RUST CHRONO DATE-TENSE ANALYZER ----------------

fn extract_and_annotate_dates(text: &str) -> Vec<String> {
    let today = Local::now().date_naive();
    let tokens: Vec<&str> = text
        .split(|c: char| {
            c.is_whitespace()
                || matches!(c, ',' | ';' | '|' | '(' | ')' | '[' | ']' | '"' | '\'' | '/')
        })
        .map(|w| w.trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '-'))
        .filter(|w| !w.is_empty())
        .collect();

    let mut exact_dates = BTreeSet::new();
    let mut month_years = BTreeSet::new();

    for &tok in &tokens {
        if tok.len() == 10 && tok.as_bytes()[4] == b'-' && tok.as_bytes()[7] == b'-' {
            if let Ok(d) = NaiveDate::parse_from_str(tok, "%Y-%m-%d") {
                if (today.year() - 4..=today.year() + 5).contains(&d.year()) {
                    exact_dates.insert(d);
                }
            }
        }
    }

    for w in tokens.windows(3) {
        if let (Some(m), Some(d), Some(y)) = (
            parse_month_name(w[0]),
            parse_day_number(w[1]),
            parse_year_number(w[2]),
        ) {
            if let Some(date) = NaiveDate::from_ymd_opt(y, m, d) {
                if (today.year() - 4..=today.year() + 5).contains(&date.year()) {
                    exact_dates.insert(date);
                }
            }
        } else if let (Some(d), Some(m), Some(y)) = (
            parse_day_number(w[0]),
            parse_month_name(w[1]),
            parse_year_number(w[2]),
        ) {
            if let Some(date) = NaiveDate::from_ymd_opt(y, m, d) {
                if (today.year() - 4..=today.year() + 5).contains(&date.year()) {
                    exact_dates.insert(date);
                }
            }
        }
    }

    for w in tokens.windows(2) {
        if let (Some(m), Some(y)) = (parse_month_name(w[0]), parse_year_number(w[1])) {
            if (today.year() - 3..=today.year() + 5).contains(&y) {
                month_years.insert((y, m));
            }
        }
    }

    let mut notes = Vec::new();
    let today_iso = today.format("%Y-%m-%d").to_string();

    for date in exact_dates.iter().rev().take(6) {
        let diff = date.signed_duration_since(today).num_days();
        let human = date.format("%B %d, %Y").to_string();
        let iso = date.format("%Y-%m-%d").to_string();

        if diff < 0 {
            notes.push(format!(
                "- {human} ({iso}): IN THE PAST ({} days ago, before {today_iso}) -> use past tense ('launched', 'released').",
                -diff
            ));
        } else if diff == 0 {
            notes.push(format!(
                "- {human} ({iso}): TODAY ({today_iso}) -> use present tense."
            ));
        } else {
            notes.push(format!(
                "- {human} ({iso}): IN THE FUTURE (in {diff} days, after {today_iso}) -> use future tense."
            ));
        }
    }

    for (y, m) in month_years.into_iter().rev().take(3) {
        if exact_dates.iter().any(|d| d.year() == y && d.month() == m) {
            continue;
        }
        if let Some(first_of_month) = NaiveDate::from_ymd_opt(y, m, 1) {
            let label = first_of_month.format("%B %Y").to_string();
            if (y, m) < (today.year(), today.month()) {
                notes.push(format!("- {label}: PAST MONTH -> use past tense."));
            } else if (y, m) > (today.year(), today.month()) {
                notes.push(format!("- {label}: FUTURE MONTH -> use future tense."));
            }
        }
    }

    notes
}

fn parse_month_name(token: &str) -> Option<u32> {
    match token.to_ascii_lowercase().as_str() {
        "jan" | "january" => Some(1),
        "feb" | "february" => Some(2),
        "mar" | "march" => Some(3),
        "apr" | "april" => Some(4),
        "may" => Some(5),
        "jun" | "june" => Some(6),
        "jul" | "july" => Some(7),
        "aug" | "august" => Some(8),
        "sep" | "sept" | "september" => Some(9),
        "oct" | "october" => Some(10),
        "nov" | "november" => Some(11),
        "dec" | "december" => Some(12),
        _ => None,
    }
}

fn parse_day_number(token: &str) -> Option<u32> {
    let lower = token.to_ascii_lowercase();
    let digits = lower
        .strip_suffix("st")
        .or_else(|| lower.strip_suffix("nd"))
        .or_else(|| lower.strip_suffix("rd"))
        .or_else(|| lower.strip_suffix("th"))
        .unwrap_or(&lower);
    let d: u32 = digits.parse().ok()?;
    if (1..=31).contains(&d) {
        Some(d)
    } else {
        None
    }
}

fn parse_year_number(token: &str) -> Option<i32> {
    if token.len() == 4 && token.bytes().all(|b| b.is_ascii_digit()) {
        let y: i32 = token.parse().ok()?;
        if (1990..=2040).contains(&y) {
            Some(y)
        } else {
            None
        }
    } else {
        None
    }
}

// ---------------- TOOL SCHEMAS & LABELS ----------------

pub fn tool_definitions(allow_online: bool) -> Vec<Value> {
    let mut tools = vec![
        json!({
            "type": "function",
            "function": {
                "name": "get_current_datetime",
                "description": "Get the user's current local date, day of week, local time, and timezone.",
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
                        "expression": { "type": "string", "description": "Math expression, e.g. '(148.50 * 1.18) / 4'" }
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
                        "value": { "type": "number" },
                        "from_unit": { "type": "string" },
                        "to_unit": { "type": "string" }
                    },
                    "required": ["value", "from_unit", "to_unit"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "manage_tasks",
                "description": "Manage the user's private to-do list, errands, or shopping checklist stored on this computer.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "action": { "type": "string", "enum": ["add", "list", "complete", "delete"] },
                        "task": { "type": "string" },
                        "category": { "type": "string" }
                    },
                    "required": ["action"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "manage_notes",
                "description": "Save, list, or delete personal notes and reminders stored privately on this computer.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "action": { "type": "string", "enum": ["save", "list", "delete"] },
                        "content": { "type": "string" }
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
                "description": "Search live web pages, Wikipedia summaries, and recent news. Always include the full subject name from conversation history rather than pronouns like 'it'.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": { "type": "string", "description": "Self-contained search query including the topic name, e.g. 'GTA 6 PC release' or 'Avengers Doomsday cast'" }
                    },
                    "required": ["query"]
                }
            }
        }));

        tools.push(json!({
            "type": "function",
            "function": {
                "name": "get_latest_news",
                "description": "Fetch live recent news headlines and publication dates on any topic.",
                "parameters": {
                    "type": "object",
                    "properties": { "topic": { "type": "string" } },
                    "required": ["topic"]
                }
            }
        }));

        tools.push(json!({
            "type": "function",
            "function": {
                "name": "read_webpage",
                "description": "Open and read a specific http:// or https:// URL pasted by the user.",
                "parameters": {
                    "type": "object",
                    "properties": { "url": { "type": "string" } },
                    "required": ["url"]
                }
            }
        }));

        tools.push(json!({
            "type": "function",
            "function": {
                "name": "convert_currency",
                "description": "Convert money between world currencies using live exchange rates (USD, INR, EUR, GBP, JPY, CAD, AUD).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "amount": { "type": "number" },
                        "from_currency": { "type": "string" },
                        "to_currency": { "type": "string" }
                    },
                    "required": ["amount", "from_currency", "to_currency"]
                }
            }
        }));

        tools.push(json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get live current weather conditions and today's high/low forecast for any city.",
                "parameters": {
                    "type": "object",
                    "properties": { "city": { "type": "string" } },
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
                    "properties": { "word": { "type": "string" } },
                    "required": ["word"]
                }
            }
        }));
    }

    tools
}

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
            if done { "Read linked webpage".into() } else { "Reading webpage...".into() }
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
            if done { "Converted measurement".into() } else { "Converting measurement...".into() }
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
            "add" => if done { "Added to your task list".into() } else { "Adding task...".into() },
            "complete" => if done { "Checked off task".into() } else { "Updating task list...".into() },
            "delete" => if done { "Removed from task list".into() } else { "Updating task list...".into() },
            _ => if done { "Checked your task list".into() } else { "Checking task list...".into() },
        },
        "get_current_datetime" => {
            if done { "Checked current date & time".into() } else { "Checking date & time...".into() }
        }
        "calculate_math" => {
            if done { "Calculated exact result".into() } else { "Running calculation...".into() }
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
            "save" => if done { "Saved to your private notes".into() } else { "Saving note...".into() },
            _ => if done { "Checked your saved notes".into() } else { "Checking saved notes...".into() },
        },
        _ => if done { "Completed helper step".into() } else { "Working...".into() },
    }
}

pub async fn execute_tool(
    app: &AppHandle,
    http: &reqwest::Client,
    name: &str,
    args: &Value,
    active_topic: Option<&str>,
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
            let raw_q = args["query"].as_str().unwrap_or("");
            let resolved_q = contextualize_tool_query(raw_q, active_topic);
            run_web_search(http, &resolved_q).await
        }
        "get_latest_news" => {
            let raw_t = args["topic"].as_str().unwrap_or("");
            let resolved_t = contextualize_tool_query(raw_t, active_topic);
            run_latest_news(http, &resolved_t).await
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

// ---------------- 1. COMPACT PLAIN-TEXT 3-WAY WEB SEARCH ----------------

pub async fn run_web_search(http: &reqwest::Client, query: &str) -> String {
    let trimmed = query.trim();
    if trimmed.is_empty() {
        return "Search query was empty.".to_string();
    }

    let entity_query = extract_wikipedia_entity_query(trimmed);

    let (ddg_results, wiki_extract, recent_news) = tokio::join!(
        fetch_duckduckgo_results(http, trimmed),
        fetch_wikipedia_extract(http, &entity_query),
        fetch_news_items(http, &entity_query, 3)
    );

    if ddg_results.is_empty() && wiki_extract.is_none() && recent_news.is_empty() {
        return format!("No live web results returned for \"{trimmed}\" (check internet connection).");
    }

    let mut combined_text = String::new();
    if let Some((_, ref summary)) = wiki_extract {
        combined_text.push_str(summary);
        combined_text.push(' ');
    }
    for (title, snippet) in &ddg_results {
        combined_text.push_str(title);
        combined_text.push(' ');
        combined_text.push_str(snippet);
        combined_text.push(' ');
    }
    for (headline, pub_date, _) in &recent_news {
        combined_text.push_str(headline);
        combined_text.push(' ');
        combined_text.push_str(pub_date);
        combined_text.push(' ');
    }

    let timeline_notes = extract_and_annotate_dates(&combined_text);
    let mut out = String::with_capacity(2200);

    if !timeline_notes.is_empty() {
        out.push_str("Timeline check relative to today:\n");
        for note in timeline_notes {
            out.push_str(&note);
            out.push('\n');
        }
    }

    if let Some((title, summary)) = wiki_extract {
        let concise_wiki = truncate_str_safe(&summary, 1300);
        out.push_str(&format!("Wikipedia ({title}): {concise_wiki}\n"));
    }

    if !recent_news.is_empty() {
        out.push_str("Recent News:\n");
        for (headline, pub_date, source) in recent_news {
            out.push_str(&format!("- {headline} ({source}, {pub_date})\n"));
        }
    }

    if !ddg_results.is_empty() {
        out.push_str("Web Snippets:\n");
        for (title, snippet) in ddg_results.into_iter().take(4) {
            let short_snip = truncate_str_safe(&snippet, 220);
            out.push_str(&format!("- {title}: {short_snip}\n"));
        }
    }

    out.trim().to_string()
}

async fn fetch_duckduckgo_results(http: &reqwest::Client, query: &str) -> Vec<(String, String)> {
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

    parse_ddg_html(&html, 4)
}

fn truncate_str_safe(s: &str, max_chars: usize) -> &str {
    match s.char_indices().nth(max_chars) {
        Some((byte_idx, _)) => &s[..byte_idx],
        None => s,
    }
}

fn parse_ddg_html(html: &str, limit: usize) -> Vec<(String, String)> {
    let mut results = Vec::new();
    let mut cursor = html;

    while results.len() < limit {
        let Some(a_idx) = cursor.find("result__a") else {
            break;
        };
        let after_class = &cursor[a_idx..];
        let Some(tag_close) = after_class.find('>') else {
            break;
        };
        let after_open = &after_class[tag_close + 1..];
        let Some(end_a) = after_open.find("</a>") else {
            break;
        };
        let title = clean_html_text(&after_open[..end_a]);

        let rest = &after_open[end_a + 4..];
        let next_result_boundary = rest.find("result__a").unwrap_or(rest.len());
        let block = &rest[..next_result_boundary];

        let mut snippet = String::new();
        if let Some(s_idx) = block.find("result__snippet") {
            let s_part = &block[s_idx..];
            if let Some(s_gt) = s_part.find('>') {
                let s_body = &s_part[s_gt + 1..];
                let raw_slice = match s_body
                    .find("</a>")
                    .or_else(|| s_body.find("</div>"))
                    .or_else(|| s_body.find("</span>"))
                {
                    Some(end_pos) => &s_body[..end_pos],
                    None => truncate_str_safe(s_body, 360),
                };
                snippet = clean_html_text(raw_slice);
            }
        }

        if !title.is_empty() && !snippet.is_empty() {
            results.push((title, snippet));
        }

        cursor = rest;
    }

    results
}

async fn fetch_wikipedia_extract(
    http: &reqwest::Client,
    entity_query: &str,
) -> Option<(String, String)> {
    let search_url = format!(
        "https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch={}&srlimit=2&utf8=1&format=json",
        url_encode(entity_query)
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
        "https://en.wikipedia.org/w/api.php?action=query&prop=extracts&exintro=1&explaintext=1&exchars=1800&redirects=1&titles={}&format=json",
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
    let extract_text = page_obj["extract"].as_str().unwrap_or("").trim().to_string();

    if extract_text.is_empty() {
        return None;
    }

    let resolved_title = page_obj["title"].as_str().unwrap_or(title).to_string();
    Some((resolved_title, extract_text))
}

// ---------------- 2. LATEST NEWS ----------------

async fn fetch_news_items(
    http: &reqwest::Client,
    topic: &str,
    max_items: usize,
) -> Vec<(String, String, String)> {
    let trimmed = topic.trim();
    let feed_url = if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("top") {
        "https://news.google.com/rss?hl=en-US&gl=US&ceid=US:en".to_string()
    } else {
        format!(
            "https://news.google.com/rss/search?q={}&hl=en-US&gl=US&ceid=US:en",
            url_encode(trimmed)
        )
    };

    let Ok(resp) = http.get(&feed_url).timeout(Duration::from_secs(7)).send().await else {
        return Vec::new();
    };
    let Ok(xml) = resp.text().await else {
        return Vec::new();
    };

    let mut headlines = Vec::new();
    let mut rest = xml.as_str();
    while headlines.len() < max_items {
        let Some(start) = rest.find("<item>") else {
            break;
        };
        let after_start = &rest[start + 6..];
        let Some(end) = after_start.find("</item>") else {
            break;
        };
        let item_xml = &after_start[..end];

        let title = clean_html_text(&extract_xml_tag(item_xml, "title"));
        let pub_date = extract_xml_tag(item_xml, "pubDate");
        let source = clean_html_text(&extract_xml_tag(item_xml, "source"));

        if !title.is_empty() {
            headlines.push((title, pub_date, source));
        }
        rest = &after_start[end + 7..];
    }

    headlines
}

async fn run_latest_news(http: &reqwest::Client, topic: &str) -> String {
    let trimmed = topic.trim();
    let headlines = fetch_news_items(http, trimmed, 6).await;
    if headlines.is_empty() {
        return "Could not reach live news feed (computer may be offline).".to_string();
    }

    let mut combined = String::new();
    let mut out = String::new();
    for (title, pub_date, source) in &headlines {
        combined.push_str(title);
        combined.push(' ');
        combined.push_str(pub_date);
        combined.push(' ');
        out.push_str(&format!("- {title} ({source}, {pub_date})\n"));
    }

    let notes = extract_and_annotate_dates(&combined);
    if notes.is_empty() {
        out
    } else {
        format!("Timeline check:\n{}\nHeadlines:\n{}", notes.join("\n"), out)
    }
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
    let excerpt: String = plain.chars().take(3200).collect();

    json!({
        "timeline_check": extract_and_annotate_dates(&excerpt),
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

// ---------------- 4. LIVE CURRENCY EXCHANGE ----------------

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

    json!({
        "amount": amount,
        "from_currency": from,
        "to_currency": to,
        "exchange_rate": rate,
        "converted_amount": format!("{converted:.2} {to}"),
        "reference_date": data["date"].as_str().unwrap_or("latest")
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
                "result": format!("{result:.4}")
                    .trim_end_matches('0')
                    .trim_end_matches('.')
                    .to_string(),
                "unit": to_raw
            })
            .to_string()
        }
        _ => json!({
            "error": format!("Cannot convert between '{from_raw}' and '{to_raw}'.")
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
        "g" | "gram" | "grams" | "g",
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

// ---------------- 6. ENGLISH DICTIONARY ----------------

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
    let cat = if category.trim().is_empty() { "general" } else { category.trim() };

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
    let high_c = wx_json["daily"]["temperature_2m_max"][0]
        .as_f64()
        .unwrap_or(temp_c);
    let low_c = wx_json["daily"]["temperature_2m_min"][0]
        .as_f64()
        .unwrap_or(temp_c);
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
