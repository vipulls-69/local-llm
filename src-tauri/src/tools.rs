use chrono::{Datelike, Local, NaiveDate, Utc};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeSet, HashSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;
use tauri::{AppHandle, Emitter, Manager};
use tokio::fs;

static NEXT_TIMER_ID: AtomicU64 = AtomicU64::new(1);

const BROWSER_USER_AGENT: &str = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36";

const WIKIMEDIA_USER_AGENT: &str =
    "PersonalAssistantDesktop/0.6.0 (https://github.com/local-ai-desk/app; support@localaidesk.example)";

#[derive(Clone, Debug)]
pub struct ResearchBlock {
    pub topic: String,
    pub query: String,
    pub summary: String,
}

#[derive(Clone, Debug)]
struct WebHit {
    title: String,
    url: String,
    snippet: String,
    engine: &'static str,
}

#[derive(Clone, Debug)]
struct WikiKnowledge {
    title: String,
    infobox_facts: Vec<(String, String)>,
    lead_summary: String,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct SavedNote {
    pub id: u64,
    pub content: String,
    pub saved_at: String,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct TodoItem {
    pub id: u64,
    pub task: String,
    pub category: String,
    pub completed: bool,
    pub created_at: String,
}

#[derive(Serialize, Clone, Debug)]
pub struct ListsAndNotesSnapshot {
    pub tasks: Vec<TodoItem>,
    pub notes: Vec<SavedNote>,
}

#[derive(Serialize, Clone, Debug)]
pub struct TimerUpdatePayload {
    pub id: u64,
    pub label: String,
    pub remaining_secs: u64,
    pub done: bool,
}

/// Builds messages[0] (system) tailored for everyday household, writing, planning, and live lookup tasks.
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
            "Current conversation subject: \"{t}\". Connect follow-ups ('make that shorter', 'swap out the oven', 'give me 3 more casual options', 'turn into a checklist', 'it', 'that') directly to what was just discussed unless the user switches topics."
        ),
        _ => "Treat follow-up edits ('make it shorter', 'less defensive', 'no oven', 'give 3 more options') as revisions of your previous reply in this thread.".to_string(),
    };

    let online_rules = if allow_online {
        "- LIVE LOOKUPS: Call `get_weather` (with `days` 1..7) when tailoring packing lists or trip plans to a city's weather. Call `web_search` or `get_latest_news` for factual questions about movies, games, release dates, products, or current events not already in the verified notes below. Never send a user's private email or message draft to `web_search`.\n\
- Call `read_webpage` for pasted URLs, `convert_currency` for live exchange rates, and `define_word` for word meanings."
    } else {
        "- Web lookup is currently OFF. Use conversation history and offline tools, and mention if live weather or current web facts need Web Lookup turned on."
    };

    let mut prompt = format!(
        "You are a warm, practical, everyday personal assistant running privately on the user's computer.\n\
PRESENT-DAY CLOCK: Today is {today_human} ({today_iso}), local time {time_now}.\n\
CONVERSATION & ITERATION:\n\
- {topic_hint}\n\
- When the user asks to tweak tone, length, ingredients, or format, revise directly without repeating long preambles.\n\
EVERYDAY HOUSEHOLD, WRITING & PLANNING HABITS:\n\
- House & Kitchen: For fridge-raid ingredients, suggest 2-3 realistic meal ideas using mostly what they have (noting basic pantry staples like oil or salt) or give clear dish-rescue fixes. Call `scale_recipe` when adjusting recipe servings, and `set_timer` when the user asks for a cooking or stain-soak timer. When creating a grocery or errand list, group items by store aisle (Produce, Dairy & Eggs, Protein & Legumes, Pantry & Spices, Bakery & Frozen, Household & Errands) and save them with `manage_tasks` (`items` array) when they ask to save or build a shopping/task list.\n\
- Quick Fixes: For stain removal, plant care, or appliance symbols, lead with the safest gentle step first (such as blotting with cool water before heat) and mention what to avoid.\n\
- Writing & Admin: For tricky messages (landlord, boss, neighbor, service provider), give a clean ready-to-send rewrite matching the requested tone (polite, firm, concise, or less defensive) without lecturing. For confusing bills, leases, manuals, or long email threads, organize into **Plain-English Summary** and **Action Items / Questions to Ask**.\n\
- Planning & Learning: For side-by-side decisions (buy vs. rent, Option A vs. B), use a compact Markdown comparison table plus practical trade-offs. For 'explain like I'm not an expert', use everyday analogies before technical terms. For travel/language prep, match the user's preferred pace (relaxed vs. packed) and include simple pronunciation guides.\n\
- High-Stakes Care: If a question involves medical symptoms, legal/lease rules, financial/tax decisions, or exact store hours/prices, include one brief, calm line reminding the user to verify exact rules or figures with official sources or a qualified professional.\n\
PRESENT-DAY TENSE:\n\
- Dates before {today_iso} (including earlier dates in {}) are IN THE PAST — use past tense ('launched', 'released'). Use future tense only for dates after {today_iso}.\n\
- Call `calculate_math` for exact math/percentages, `convert_units` for kitchen/travel measurements, and `manage_notes` for personal reminders.\n\
{online_rules}",
        now.year()
    );

    if !research_blocks.is_empty() {
        prompt.push_str("\n\n=== VERIFIED LIVE WEB & WIKIPEDIA FACTS FOR THIS CONVERSATION ===\n");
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

// ---------------- EVERYDAY OFFLINE PROMPT GUARD & TOPIC TRACKING ----------------

/// Returns true for private writing drafts, pasted documents, fridge-raid recipes, stain/plant fixes,
/// checklists, pros/cons comparisons, and tone edits so we keep them fast and private locally
/// instead of firing proactive web searches.
fn is_everyday_offline_prompt(text: &str) -> bool {
    let trimmed = text.trim();
    if trimmed.contains('\n') || trimmed.len() > 230 || trimmed.contains('"') && trimmed.len() > 110
    {
        return true;
    }

    let lower = trimmed.to_lowercase();
    let everyday_cues = [
        // Kitchen & house
        "fridge",
        "leftover",
        "ingredients",
        "recipe",
        "what can i cook",
        "what can i make",
        "salty soup",
        "too salty",
        "overly salty",
        "dry chicken",
        "rescue ",
        "swap out",
        "no oven",
        "without an oven",
        "grocery",
        "shopping list",
        "by aisle",
        "errand",
        "stain",
        "fabric",
        "bleach",
        "laundry",
        "drooping",
        "yellow leaves",
        "overwater",
        "appliance symbol",
        "set a timer",
        "timer for",
        "scale this recipe",
        // Writing, messages & admin
        "landlord",
        "neighbor",
        "service provider",
        "my boss",
        "polite",
        "less defensive",
        "more firm",
        "firmer",
        "concise",
        "tone",
        "rough draft",
        "rewrite",
        "rephrase",
        "make that shorter",
        "make it shorter",
        "casual options",
        "more options",
        "plain english",
        "plain-english",
        "action items",
        "billing notice",
        "confusing",
        "birthday note",
        "rsvp",
        "complaint email",
        "packing list",
        "packing checklist",
        // Planning, decisions & learning
        "pros and cons",
        "pros/cons",
        "side by side",
        "buy vs",
        "buying vs",
        "rent vs",
        "renting vs",
        "checklist for",
        "turn into a checklist",
        "not an expert",
        "explain this",
        "explain like",
        "idiom",
        "everyday phrases",
        "relaxed pace",
        "packed pace",
        "day-by-day",
    ];

    everyday_cues.iter().any(|cue| lower.contains(cue))
}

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

    let latest = user_msgs[user_msgs.len() - 1];
    if !is_everyday_offline_prompt(latest)
        && !has_referential_pronoun(latest)
        && !is_pure_continuation_phrase(latest)
    {
        if let Some(candidate) = extract_topic_phrase(latest) {
            if has_named_entity_cue(latest)
                || user_msgs.len() == 1
                || !starts_with_followup_cue(latest)
            {
                return Some(candidate);
            }
        }
    }

    for &msg in user_msgs[..user_msgs.len() - 1].iter().rev() {
        if is_everyday_offline_prompt(msg)
            || has_referential_pronoun(msg)
            || is_pure_continuation_phrase(msg)
        {
            continue;
        }
        if let Some(candidate) = extract_topic_phrase(msg) {
            return Some(candidate);
        }
    }

    fallback_topic.map(|s| s.to_string())
}

pub fn plan_proactive_web_query(
    last_user_text: &str,
    has_prior_turns: bool,
    active_topic: Option<&str>,
    existing_research: &[ResearchBlock],
) -> Option<String> {
    let trimmed = last_user_text.trim();
    if trimmed.len() < 3 || trimmed.len() > 240 {
        return None;
    }
    if is_everyday_offline_prompt(trimmed) {
        return None;
    }

    let lower = trimmed.to_lowercase();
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
        "translate ",
        "summarize what you",
        "summarize this:",
        "make it ",
        "make that ",
        "keep it ",
        "give me ",
        "turn that into",
        "turn it into",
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

    let web_triggers = [
        "launch",
        "launched",
        "release",
        "released",
        "premiere",
        "premiered",
        "debut",
        "debuted",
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
        "collection",
        "cast of",
        "who directed",
        "director of",
        "starring",
        "trailer",
        "gameplay",
        "gta",
        "avengers",
        "doomsday",
        "doom day",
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
        "net worth",
        "who won",
        "winner",
        "game awards",
        "score",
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

pub fn contextualize_tool_query(raw_query: &str, active_topic: Option<&str>) -> String {
    let trimmed = raw_query.trim();
    let Some(topic) = active_topic else {
        return trimmed.to_string();
    };
    if trimmed.to_lowercase().contains(&topic.to_lowercase()) {
        return trimmed.to_string();
    }
    if has_referential_pronoun(trimmed)
        || is_pure_continuation_phrase(trimmed)
        || (trimmed.split_whitespace().count() <= 2 && !has_named_entity_cue(trimmed))
    {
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
        "tell",
        "me",
        "more",
        "about",
        "it",
        "its",
        "that",
        "this",
        "them",
        "him",
        "her",
        "info",
        "information",
        "details",
        "detail",
        "please",
        "can",
        "could",
        "you",
        "give",
        "share",
        "explain",
        "elaborate",
        "further",
        "on",
        "go",
        "continue",
        "what",
        "else",
        "anything",
        "other",
        "things",
        "know",
        "some",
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
        if s.len() >= p.len()
            && s.is_char_boundary(p.len())
            && s[..p.len()].eq_ignore_ascii_case(p)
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
        "when",
        "what",
        "who",
        "where",
        "which",
        "how",
        "why",
        "did",
        "does",
        "do",
        "was",
        "were",
        "is",
        "are",
        "has",
        "have",
        "had",
        "will",
        "would",
        "can",
        "could",
        "launch",
        "launched",
        "launches",
        "launching",
        "release",
        "released",
        "releases",
        "releasing",
        "premiere",
        "premiered",
        "date",
        "time",
        "come",
        "came",
        "coming",
        "out",
        "yet",
        "now",
        "already",
        "happen",
        "happened",
        "tell",
        "me",
        "more",
        "info",
        "information",
        "details",
        "about",
        "the",
        "a",
        "an",
        "in",
        "on",
        "for",
        "of",
        "to",
        "its",
        "exact",
        "official",
        "theaters",
        "theatres",
        "console",
        "consoles",
        "latest",
        "status",
        "update",
        "please",
        "and",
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

fn strip_audit_timestamps(input: &str) -> String {
    let lower = input.to_ascii_lowercase();
    let markers = [
        "checked for updates on ",
        "last updated on ",
        "last modified on ",
        "page updated on ",
        "retrieved on ",
        "accessed on ",
    ];

    let mut masked = input.as_bytes().to_vec();
    for marker in markers {
        let mut search_from = 0;
        while let Some(rel) = lower[search_from..].find(marker) {
            let start = search_from + rel;
            let mask_end = (start + marker.len() + 28).min(masked.len());
            for b in &mut masked[start..mask_end] {
                if b.is_ascii() {
                    *b = b' ';
                }
            }
            search_from = mask_end;
        }
    }
    String::from_utf8_lossy(&masked).into_owned()
}

fn extract_and_annotate_dates(raw_fact_text: &str) -> Vec<String> {
    let cleaned_text = strip_audit_timestamps(raw_fact_text);
    let today = Local::now().date_naive();
    let tokens: Vec<&str> = cleaned_text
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
                "- {human} ({iso}): IN THE PAST ({} days ago, before {today_iso}) -> use past tense ('launched', 'released', 'premiered').",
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
                "description": "Convert kitchen, household, or travel measurements offline: length (km, m, cm, mm, mi, ft, in), weight (kg, g, lb, oz), temperature (c, f, k), cooking volume (l, ml, gal, cup, tbsp, tsp, fl_oz), and speed (kmh, mph).",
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
                "name": "scale_recipe",
                "description": "Accurately scale recipe ingredient amounts (including fractions like '1 1/2 cups' or '3/4 tsp') from original servings to target servings.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "from_servings": { "type": "number", "description": "Original number of servings, e.g. 4" },
                        "to_servings": { "type": "number", "description": "Desired number of servings, e.g. 2 or 6" },
                        "ingredients": {
                            "type": "array",
                            "items": { "type": "string" },
                            "description": "Ingredient lines, e.g. ['1 1/2 cups rice', '3/4 tsp salt', '2 cloves garlic']"
                        }
                    },
                    "required": ["from_servings", "to_servings", "ingredients"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "set_timer",
                "description": "Start a live countdown timer in the app header for cooking, simmering, baking, tea, or soaking a stain.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "minutes": { "type": "number", "description": "Duration in minutes (supports decimals like 0.5 for 30 seconds)" },
                        "label": { "type": "string", "description": "Short label, e.g. 'Simmer rice' or 'Cold-water stain soak'" }
                    },
                    "required": ["minutes"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "manage_tasks",
                "description": "Save, view, check off, or delete items in the user's grocery list, errands, packing list, or event/moving checklist. Pass multiple items together in `items` grouped by store aisle ('Produce', 'Dairy & Eggs', 'Protein & Legumes', 'Pantry & Spices', 'Bakery & Frozen', 'Household & Errands', 'Packing & Travel').",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "action": { "type": "string", "enum": ["add", "list", "complete", "delete"] },
                        "task": { "type": "string", "description": "Single item text, or keyword/ID when completing or deleting" },
                        "category": { "type": "string", "description": "Store aisle or checklist section" },
                        "items": {
                            "type": "array",
                            "description": "Batch of items to add at once with aisle/category tags",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "task": { "type": "string" },
                                    "category": { "type": "string" }
                                },
                                "required": ["task"]
                            }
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
                "name": "get_weather",
                "description": "Get live current weather plus a multi-day daily forecast (1 to 7 days of highs, lows, and rain probability) — ideal for daily plans or weather-tailored packing lists.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": { "type": "string", "description": "City or destination name" },
                        "days": { "type": "integer", "description": "Number of forecast days (1 to 7, default 3)" }
                    },
                    "required": ["city"]
                }
            }
        }));

        tools.push(json!({
            "type": "function",
            "function": {
                "name": "web_search",
                "description": "Search live web engines, Wikipedia Infoboxes, and news for public factual topics. Do not use for private user emails or message drafts.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": { "type": "string", "description": "Self-contained public search query" }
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
                format!("Searched live web for \"{q}\"")
            } else {
                format!("Searching live web for \"{q}\"...")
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
        "scale_recipe" => {
            if done {
                "Scaled recipe portions".into()
            } else {
                "Scaling recipe portions...".into()
            }
        }
        "set_timer" => {
            let label = args["label"].as_str().unwrap_or("Timer").trim();
            if done {
                format!("Started timer: {label}")
            } else {
                format!("Starting timer: {label}...")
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
                    "Saved to your Lists & Notes drawer".into()
                } else {
                    "Saving items to your list...".into()
                }
            }
            "complete" => {
                if done {
                    "Checked off list item".into()
                } else {
                    "Updating your list...".into()
                }
            }
            "delete" => {
                if done {
                    "Removed from your list".into()
                } else {
                    "Updating your list...".into()
                }
            }
            _ => {
                if done {
                    "Checked your saved lists".into()
                } else {
                    "Checking your saved lists...".into()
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
            let city = args["city"].as_str().unwrap_or("destination").trim();
            if done {
                format!("Checked weather forecast for {city}")
            } else {
                format!("Checking weather forecast for {city}...")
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
        "scale_recipe" => run_scale_recipe(args),
        "set_timer" => run_set_timer(app, args),
        "manage_tasks" => run_tasks(app, args).await,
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
            let days = args["days"].as_u64().unwrap_or(3).clamp(1, 7);
            run_weather(http, city, days).await
        }
        "define_word" => {
            let word = args["word"].as_str().unwrap_or("");
            run_define_word(http, word).await
        }
        other => json!({ "error": format!("Unknown tool: {other}") }).to_string(),
    }
}

// ---------------- NEW HOUSEHOLD TOOLS: RECIPE SCALER & LIVE COUNTDOWN TIMER ----------------

fn run_scale_recipe(args: &Value) -> String {
    let from = args["from_servings"]
        .as_f64()
        .or_else(|| args["from_servings"].as_str().and_then(|s| s.parse().ok()))
        .unwrap_or(1.0);
    let to = args["to_servings"]
        .as_f64()
        .or_else(|| args["to_servings"].as_str().and_then(|s| s.parse().ok()))
        .unwrap_or(1.0);

    if from <= 0.0 || to <= 0.0 {
        return json!({ "error": "Servings must be greater than zero." }).to_string();
    }

    let ratio = to / from;
    let mut scaled_lines = Vec::new();

    if let Some(arr) = args["ingredients"].as_array() {
        for item in arr {
            if let Some(line) = item.as_str() {
                scaled_lines.push(scale_single_ingredient_line(line, ratio));
            }
        }
    }

    json!({
        "original_servings": from,
        "target_servings": to,
        "scale_factor": format!("{ratio:.2}"),
        "scaled_ingredients": scaled_lines
    })
    .to_string()
}

fn scale_single_ingredient_line(raw_line: &str, ratio: f64) -> String {
    let normalized = raw_line
        .trim()
        .trim_start_matches(|c: char| matches!(c, '-' | '*' | '•'))
        .trim()
        .replace('½', " 1/2")
        .replace('¼', " 1/4")
        .replace('¾', " 3/4")
        .replace('⅓', " 1/3")
        .replace('⅔', " 2/3")
        .replace('⅛', " 1/8");

    let tokens: Vec<&str> = normalized.split_whitespace().collect();
    if tokens.is_empty() {
        return String::new();
    }

    if let Some((qty, consumed)) = parse_leading_quantity(&tokens) {
        let scaled = qty * ratio;
        let pretty_qty = format_kitchen_quantity(scaled);
        let remainder = tokens[consumed..].join(" ");
        if remainder.is_empty() {
            pretty_qty
        } else {
            format!("{pretty_qty} {remainder}")
        }
    } else {
        normalized
    }
}

fn parse_leading_quantity(tokens: &[&str]) -> Option<(f64, usize)> {
    let first = parse_number_or_fraction(tokens[0])?;
    if tokens.len() >= 2 && tokens[1].contains('/') {
        if let Some(frac) = parse_number_or_fraction(tokens[1]) {
            return Some((first + frac, 2));
        }
    }
    Some((first, 1))
}

fn parse_number_or_fraction(tok: &str) -> Option<f64> {
    if let Some((num_s, den_s)) = tok.split_once('/') {
        let n: f64 = num_s.parse().ok()?;
        let d: f64 = den_s.parse().ok()?;
        if d > 0.0 {
            return Some(n / d);
        }
        return None;
    }
    tok.parse::<f64>().ok()
}

fn format_kitchen_quantity(val: f64) -> String {
    if val <= 0.0 {
        return "0".into();
    }
    let whole = val.floor() as i64;
    let frac = val - (whole as f64);

    let common_fracs = [
        (0.0, ""),
        (0.125, "1/8"),
        (0.25, "1/4"),
        (1.0 / 3.0, "1/3"),
        (0.5, "1/2"),
        (2.0 / 3.0, "2/3"),
        (0.75, "3/4"),
        (1.0, "CARRY"),
    ];

    for (target, label) in common_fracs {
        if (frac - target).abs() <= 0.035 {
            if label == "CARRY" {
                return format!("{}", whole + 1);
            }
            if label.is_empty() {
                return format!("{whole}");
            }
            if whole == 0 {
                return label.to_string();
            }
            return format!("{whole} {label}");
        }
    }

    format!("{val:.2}")
        .trim_end_matches('0')
        .trim_end_matches('.')
        .to_string()
}

fn run_set_timer(app: &AppHandle, args: &Value) -> String {
    let minutes = args["minutes"]
        .as_f64()
        .or_else(|| args["minutes"].as_str().and_then(|s| s.parse().ok()))
        .unwrap_or(0.0);

    let total_secs = (minutes * 60.0).round() as u64;
    if total_secs == 0 || total_secs > 14_400 {
        return json!({
            "error": "Timer duration must be between 5 seconds and 240 minutes (4 hours)."
        })
        .to_string();
    }

    let label = args["label"]
        .as_str()
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .unwrap_or("Kitchen / Household Timer")
        .to_string();

    let id = NEXT_TIMER_ID.fetch_add(1, Ordering::SeqCst);
    let handle = app.clone();
    let label_for_task = label.clone();

    let _ = app.emit(
        "timer-updated",
        TimerUpdatePayload {
            id,
            label: label.clone(),
            remaining_secs: total_secs,
            done: false,
        },
    );

    tauri::async_runtime::spawn(async move {
        let mut rem = total_secs;
        while rem > 0 {
            tokio::time::sleep(Duration::from_secs(1)).await;
            rem -= 1;
            let _ = handle.emit(
                "timer-updated",
                TimerUpdatePayload {
                    id,
                    label: label_for_task.clone(),
                    remaining_secs: rem,
                    done: rem == 0,
                },
            );
        }
    });

    json!({
        "status": "started",
        "timer_id": id,
        "label": label,
        "duration_seconds": total_secs
    })
    .to_string()
}

// ---------------- AISLE-GROUPED CHECKLISTS & NOTES (CHAT + UI DRAWER SYNC) ----------------

fn tasks_file_path(app: &AppHandle) -> Result<PathBuf, String> {
    let base = app
        .path()
        .app_local_data_dir()
        .map_err(|e| format!("Cannot access app data folder: {e}"))?;
    Ok(base.join("assistant_tasks.json"))
}

fn notes_file_path(app: &AppHandle) -> Result<PathBuf, String> {
    let base = app
        .path()
        .app_local_data_dir()
        .map_err(|e| format!("Cannot access app data folder: {e}"))?;
    Ok(base.join("assistant_notes.json"))
}

fn infer_aisle_or_category(task_text: &str, raw_category: &str) -> String {
    let clean_cat = raw_category.trim();
    if !clean_cat.is_empty() && !clean_cat.eq_ignore_ascii_case("general") {
        let lower_cat = clean_cat.to_lowercase();
        return match lower_cat.as_str() {
            "produce" | "fruits" | "vegetables" | "veggies" => "Produce".into(),
            "dairy" | "dairy & eggs" | "eggs" => "Dairy & Eggs".into(),
            "meat" | "protein" | "seafood" | "protein & legumes" => "Protein & Legumes".into(),
            "pantry" | "dry goods" | "spices" | "canned" => "Pantry & Spices".into(),
            "bakery" | "frozen" | "bakery & frozen" => "Bakery & Frozen".into(),
            "household" | "cleaning" | "errands" => "Household & Errands".into(),
            "packing" | "travel" => "Packing & Travel".into(),
            "shopping" | "groceries" => infer_aisle_from_item_words(task_text),
            _ => {
                let mut chars = clean_cat.chars();
                match chars.next() {
                    Some(first) => first.to_uppercase().collect::<String>() + chars.as_str(),
                    None => "General & Errands".into(),
                }
            }
        };
    }

    infer_aisle_from_item_words(task_text)
}

fn infer_aisle_from_item_words(task_text: &str) -> String {
    let lower = task_text.to_lowercase();
    let produce = [
        "pepper", "onion", "garlic", "tomato", "spinach", "lettuce", "cilantro", "coriander",
        "ginger", "lemon", "lime", "apple", "banana", "berry", "berries", "potato", "carrot",
        "broccoli", "cucumber", "avocado", "mushroom", "herb",
    ];
    if produce.iter().any(|w| lower.contains(w)) {
        return "Produce".into();
    }

    let dairy = [
        "milk", "egg", "cheese", "yogurt", "curd", "butter", "cream", "paneer", "ghee",
    ];
    if dairy.iter().any(|w| lower.contains(w)) {
        return "Dairy & Eggs".into();
    }

    let protein = [
        "chicken", "turkey", "beef", "fish", "salmon", "shrimp", "tofu", "chickpea", "lentil",
        "dal", "beans", "kidney bean", "black bean",
    ];
    if protein.iter().any(|w| lower.contains(w)) {
        return "Protein & Legumes".into();
    }

    let pantry = [
        "rice", "pasta", "noodle", "flour", "oil", "olive oil", "vinegar", "soy sauce", "sauce",
        "spice", "cumin", "turmeric", "paprika", "salt", "sugar", "honey", "oat", "almond",
        "walnut", "peanut", "coffee", "tea", "broth", "stock", "canned",
    ];
    if pantry.iter().any(|w| lower.contains(w)) {
        return "Pantry & Spices".into();
    }

    let bakery_frozen = ["bread", "loaf", "tortilla", "wrap", "bun", "frozen", "peas", "ice cream"];
    if bakery_frozen.iter().any(|w| lower.contains(w)) {
        return "Bakery & Frozen".into();
    }

    let packing = ["passport", "charger", "adapter", "jacket", "umbrella", "sunscreen", "toiletries"];
    if packing.iter().any(|w| lower.contains(w)) {
        return "Packing & Travel".into();
    }

    "General & Errands".into()
}

async fn load_tasks_vec(app: &AppHandle) -> Result<(PathBuf, Vec<TodoItem>), String> {
    let path = tasks_file_path(app)?;
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent).await;
    }
    let items: Vec<TodoItem> = if let Ok(raw) = fs::read_to_string(&path).await {
        serde_json::from_str(&raw).unwrap_or_default()
    } else {
        Vec::new()
    };
    Ok((path, items))
}

async fn save_tasks_vec(app: &AppHandle, path: &PathBuf, items: &[TodoItem]) -> Result<(), String> {
    let serialized = serde_json::to_string_pretty(items).map_err(|e| e.to_string())?;
    fs::write(path, serialized).await.map_err(|e| e.to_string())?;
    let _ = app.emit("tasks-notes-updated", true);
    Ok(())
}

async fn load_notes_vec(app: &AppHandle) -> Result<(PathBuf, Vec<SavedNote>), String> {
    let path = notes_file_path(app)?;
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent).await;
    }
    let notes: Vec<SavedNote> = if let Ok(raw) = fs::read_to_string(&path).await {
        serde_json::from_str(&raw).unwrap_or_default()
    } else {
        Vec::new()
    };
    Ok((path, notes))
}

async fn save_notes_vec(app: &AppHandle, path: &PathBuf, notes: &[SavedNote]) -> Result<(), String> {
    let serialized = serde_json::to_string_pretty(notes).map_err(|e| e.to_string())?;
    fs::write(path, serialized).await.map_err(|e| e.to_string())?;
    let _ = app.emit("tasks-notes-updated", true);
    Ok(())
}

async fn run_tasks(app: &AppHandle, args: &Value) -> String {
    let Ok((path, mut items)) = load_tasks_vec(app).await else {
        return json!({ "error": "Could not access local tasks storage." }).to_string();
    };

    let action = args["action"].as_str().unwrap_or("list");
    let single_task = args["task"].as_str().unwrap_or("").trim();
    let default_cat = args["category"].as_str().unwrap_or("");

    match action {
        "add" => {
            let mut batch: Vec<(String, String)> = Vec::new();

            if let Some(arr) = args["items"].as_array() {
                for entry in arr {
                    if let Some(s) = entry.as_str() {
                        let clean = s.trim();
                        if !clean.is_empty() {
                            batch.push((clean.to_string(), default_cat.to_string()));
                        }
                    } else if let Some(t) = entry["task"].as_str() {
                        let clean = t.trim();
                        let cat = entry["category"].as_str().unwrap_or(default_cat);
                        if !clean.is_empty() {
                            batch.push((clean.to_string(), cat.to_string()));
                        }
                    }
                }
            }

            if !single_task.is_empty() {
                for line in single_task.lines() {
                    let clean = line
                        .trim()
                        .trim_start_matches(|c: char| matches!(c, '-' | '*' | '•'))
                        .trim();
                    if !clean.is_empty() {
                        batch.push((clean.to_string(), default_cat.to_string()));
                    }
                }
            }

            if batch.is_empty() {
                return json!({ "error": "Provide `task` or `items` to add." }).to_string();
            }

            let mut next_id = items.iter().map(|t| t.id).max().unwrap_or(0) + 1;
            let now_str = Local::now().format("%Y-%m-%d %I:%M %p").to_string();
            let mut added = Vec::new();

            for (raw_task, raw_cat) in batch {
                let already_open = items
                    .iter()
                    .any(|existing| !existing.completed && existing.task.eq_ignore_ascii_case(&raw_task));
                if already_open {
                    continue;
                }
                let category = infer_aisle_or_category(&raw_task, &raw_cat);
                let item = TodoItem {
                    id: next_id,
                    task: raw_task,
                    category,
                    completed: false,
                    created_at: now_str.clone(),
                };
                next_id += 1;
                items.push(item.clone());
                added.push(item);
            }

            let _ = save_tasks_vec(app, &path, &items).await;
            json!({
                "status": "added",
                "added_count": added.len(),
                "added_items": added
            })
            .to_string()
        }
        "complete" => {
            let needle = single_task.to_lowercase();
            let mut matched = 0usize;
            for item in &mut items {
                if !item.completed
                    && (item.id.to_string() == needle
                        || (!needle.is_empty() && item.task.to_lowercase().contains(&needle)))
                {
                    item.completed = true;
                    matched += 1;
                }
            }
            let _ = save_tasks_vec(app, &path, &items).await;
            json!({ "status": "completed", "updated_count": matched }).to_string()
        }
        "delete" => {
            let before = items.len();
            let needle = single_task.to_lowercase();
            items.retain(|t| {
                t.id.to_string() != needle
                    && (needle.is_empty() || !t.task.to_lowercase().contains(&needle))
            });
            let removed = before.saturating_sub(items.len());
            let _ = save_tasks_vec(app, &path, &items).await;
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

async fn run_notes(app: &AppHandle, action: &str, content: &str) -> String {
    let Ok((path, mut notes)) = load_notes_vec(app).await else {
        return json!({ "error": "Could not access local notes storage." }).to_string();
    };
    let trimmed = content.trim();

    match action {
        "save" => {
            if trimmed.is_empty() {
                return json!({ "error": "Note content cannot be empty." }).to_string();
            }
            let next_id = notes.iter().map(|n| n.id).max().unwrap_or(0) + 1;
            let note = SavedNote {
                id: next_id,
                content: trimmed.to_string(),
                saved_at: Local::now().format("%Y-%m-%d %I:%M %p").to_string(),
            };
            notes.push(note.clone());
            let _ = save_notes_vec(app, &path, &notes).await;
            json!({ "status": "saved", "note": note }).to_string()
        }
        "delete" => {
            let before = notes.len();
            let needle = trimmed.to_lowercase();
            notes.retain(|n| {
                !n.content.to_lowercase().contains(&needle) && n.id.to_string() != needle
            });
            let removed = before.saturating_sub(notes.len());
            let _ = save_notes_vec(app, &path, &notes).await;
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

// --- Direct Helpers for the React Slide-Out Lists & Notes Drawer ---

pub async fn get_lists_and_notes_snapshot(app: &AppHandle) -> Result<ListsAndNotesSnapshot, String> {
    let (_, tasks) = load_tasks_vec(app).await?;
    let (_, mut notes) = load_notes_vec(app).await?;
    notes.reverse();
    Ok(ListsAndNotesSnapshot { tasks, notes })
}

pub async fn ui_add_task(
    app: &AppHandle,
    task: &str,
    category: &str,
) -> Result<ListsAndNotesSnapshot, String> {
    let trimmed = task.trim();
    if trimmed.is_empty() {
        return get_lists_and_notes_snapshot(app).await;
    }
    let (path, mut items) = load_tasks_vec(app).await?;
    let next_id = items.iter().map(|t| t.id).max().unwrap_or(0) + 1;
    items.push(TodoItem {
        id: next_id,
        task: trimmed.to_string(),
        category: infer_aisle_or_category(trimmed, category),
        completed: false,
        created_at: Local::now().format("%Y-%m-%d %I:%M %p").to_string(),
    });
    save_tasks_vec(app, &path, &items).await?;
    get_lists_and_notes_snapshot(app).await
}

pub async fn ui_toggle_task(app: &AppHandle, id: u64) -> Result<ListsAndNotesSnapshot, String> {
    let (path, mut items) = load_tasks_vec(app).await?;
    for item in &mut items {
        if item.id == id {
            item.completed = !item.completed;
            break;
        }
    }
    save_tasks_vec(app, &path, &items).await?;
    get_lists_and_notes_snapshot(app).await
}

pub async fn ui_delete_task(app: &AppHandle, id: u64) -> Result<ListsAndNotesSnapshot, String> {
    let (path, mut items) = load_tasks_vec(app).await?;
    items.retain(|t| t.id != id);
    save_tasks_vec(app, &path, &items).await?;
    get_lists_and_notes_snapshot(app).await
}

pub async fn ui_clear_completed_tasks(app: &AppHandle) -> Result<ListsAndNotesSnapshot, String> {
    let (path, mut items) = load_tasks_vec(app).await?;
    items.retain(|t| !t.completed);
    save_tasks_vec(app, &path, &items).await?;
    get_lists_and_notes_snapshot(app).await
}

pub async fn ui_add_note(app: &AppHandle, content: &str) -> Result<ListsAndNotesSnapshot, String> {
    let trimmed = content.trim();
    if trimmed.is_empty() {
        return get_lists_and_notes_snapshot(app).await;
    }
    let (path, mut notes) = load_notes_vec(app).await?;
    let next_id = notes.iter().map(|n| n.id).max().unwrap_or(0) + 1;
    notes.push(SavedNote {
        id: next_id,
        content: trimmed.to_string(),
        saved_at: Local::now().format("%Y-%m-%d %I:%M %p").to_string(),
    });
    save_notes_vec(app, &path, &notes).await?;
    get_lists_and_notes_snapshot(app).await
}

pub async fn ui_delete_note(app: &AppHandle, id: u64) -> Result<ListsAndNotesSnapshot, String> {
    let (path, mut notes) = load_notes_vec(app).await?;
    notes.retain(|n| n.id != id);
    save_notes_vec(app, &path, &notes).await?;
    get_lists_and_notes_snapshot(app).await
}

// ---------------- MULTI-ENGINE LIVE WEB SEARCH + WIKIPEDIA INFOBOX ----------------

pub async fn run_web_search(http: &reqwest::Client, query: &str) -> String {
    let trimmed = query.trim();
    if trimmed.is_empty() {
        return "Search query was empty.".to_string();
    }

    let entity_query = extract_wikipedia_entity_query(trimmed);

    let (bing_hits, brave_hits, ddg_hits, recent_news) = tokio::join!(
        fetch_bing_rss(http, trimmed),
        fetch_brave_html(http, trimmed),
        fetch_duckduckgo_results(http, trimmed),
        fetch_news_items(http, &entity_query, 4)
    );

    let merged_web_hits = merge_web_hits(vec![bing_hits, brave_hits, ddg_hits], 8);

    let (wiki_knowledge, top_page_excerpt) = tokio::join!(
        fetch_wikipedia_knowledge(http, trimmed, &entity_query, &merged_web_hits),
        fetch_top_organic_page_excerpt(http, &merged_web_hits)
    );

    if merged_web_hits.is_empty()
        && wiki_knowledge.is_none()
        && recent_news.is_empty()
        && top_page_excerpt.is_none()
    {
        return format!(
            "No live web results returned for \"{trimmed}\" (check internet connection)."
        );
    }

    let mut fact_dates_corpus = String::new();
    if let Some(ref wk) = wiki_knowledge {
        for (k, v) in &wk.infobox_facts {
            fact_dates_corpus.push_str(k);
            fact_dates_corpus.push_str(": ");
            fact_dates_corpus.push_str(v);
            fact_dates_corpus.push('\n');
        }
        fact_dates_corpus.push_str(&wk.lead_summary);
        fact_dates_corpus.push(' ');
    }
    for hit in &merged_web_hits {
        fact_dates_corpus.push_str(&hit.title);
        fact_dates_corpus.push(' ');
        fact_dates_corpus.push_str(&hit.snippet);
        fact_dates_corpus.push(' ');
    }
    if let Some((_, ref excerpt)) = top_page_excerpt {
        fact_dates_corpus.push_str(excerpt);
    }

    let timeline_notes = extract_and_annotate_dates(&fact_dates_corpus);
    let mut out = String::with_capacity(3200);

    if !timeline_notes.is_empty() {
        out.push_str("Timeline check relative to today:\n");
        for note in timeline_notes {
            out.push_str(&note);
            out.push('\n');
        }
    }

    if let Some(wk) = wiki_knowledge {
        if !wk.infobox_facts.is_empty() {
            out.push_str(&format!(
                "\nVerified Facts (Wikipedia Infobox — {}):\n",
                wk.title
            ));
            for (k, v) in wk.infobox_facts {
                out.push_str(&format!("- {k}: {v}\n"));
            }
        }
        if !wk.lead_summary.is_empty() {
            let concise_lead = truncate_str_safe(&wk.lead_summary, 1100);
            out.push_str(&format!("\nWikipedia Summary ({}): {concise_lead}\n", wk.title));
        }
    }

    if !merged_web_hits.is_empty() {
        out.push_str("\nLive Web Search Results:\n");
        for hit in merged_web_hits.iter().take(6) {
            let short_snip = truncate_str_safe(&hit.snippet, 260);
            out.push_str(&format!("- [{}] {}: {}\n", hit.engine, hit.title, short_snip));
        }
    }

    if let Some((source_url, excerpt)) = top_page_excerpt {
        let short_excerpt = truncate_str_safe(&excerpt, 850);
        out.push_str(&format!(
            "\nTop Live Webpage Excerpt ({source_url}):\n{short_excerpt}\n"
        ));
    }

    if !recent_news.is_empty() {
        out.push_str("\nRecent News Headlines (timestamps reflect article publication):\n");
        for (headline, pub_date, source) in recent_news {
            out.push_str(&format!(
                "- {headline} ({source} — article published: {pub_date})\n"
            ));
        }
    }

    out.trim().to_string()
}

fn merge_web_hits(batches: Vec<Vec<WebHit>>, max_total: usize) -> Vec<WebHit> {
    let mut seen_urls = HashSet::new();
    let mut seen_titles = HashSet::new();
    let mut merged = Vec::with_capacity(max_total);

    for batch in batches {
        for hit in batch {
            if merged.len() >= max_total {
                return merged;
            }
            let norm_url = normalize_url_key(&hit.url);
            let norm_title = hit.title.to_ascii_lowercase();
            if (!norm_url.is_empty() && !seen_urls.insert(norm_url))
                || (!norm_title.is_empty() && !seen_titles.insert(norm_title))
            {
                continue;
            }
            merged.push(hit);
        }
    }
    merged
}

fn normalize_url_key(url: &str) -> String {
    url.trim()
        .trim_start_matches("https://")
        .trim_start_matches("http://")
        .trim_start_matches("www.")
        .trim_end_matches('/')
        .to_ascii_lowercase()
}

async fn fetch_bing_rss(http: &reqwest::Client, query: &str) -> Vec<WebHit> {
    let url = format!(
        "https://www.bing.com/search?q={}&format=rss&setlang=en-US&ensearch=1",
        url_encode(query)
    );

    let Ok(resp) = http
        .get(&url)
        .header("User-Agent", BROWSER_USER_AGENT)
        .header(
            "Accept",
            "application/rss+xml, application/xml, text/xml;q=0.9, */*;q=0.8",
        )
        .header("Accept-Language", "en-US,en;q=0.9")
        .timeout(Duration::from_millis(4500))
        .send()
        .await
    else {
        return Vec::new();
    };

    if resp.status() != reqwest::StatusCode::OK {
        return Vec::new();
    }

    let Ok(xml) = resp.text().await else {
        return Vec::new();
    };

    let mut hits = Vec::new();
    let mut rest = xml.as_str();
    while hits.len() < 6 {
        let Some(start) = rest.find("<item>") else {
            break;
        };
        let after_start = &rest[start + 6..];
        let Some(end) = after_start.find("</item>") else {
            break;
        };
        let item_xml = &after_start[..end];

        let title = clean_html_text(&extract_xml_tag(item_xml, "title"));
        let link = unescape_xml_url(&extract_xml_tag(item_xml, "link"));
        let desc = clean_html_text(&extract_xml_tag(item_xml, "description"));

        if !title.is_empty() && !desc.is_empty() {
            hits.push(WebHit {
                title,
                url: link,
                snippet: desc,
                engine: "Bing",
            });
        }
        rest = &after_start[end + 7..];
    }

    hits
}

async fn fetch_brave_html(http: &reqwest::Client, query: &str) -> Vec<WebHit> {
    let url = format!(
        "https://search.brave.com/search?q={}&source=web",
        url_encode(query)
    );

    let Ok(resp) = http
        .get(&url)
        .header("User-Agent", BROWSER_USER_AGENT)
        .header("Accept", "text/html,application/xhtml+xml")
        .header("Accept-Language", "en-US,en;q=0.9")
        .timeout(Duration::from_millis(4500))
        .send()
        .await
    else {
        return Vec::new();
    };

    if resp.status() != reqwest::StatusCode::OK {
        return Vec::new();
    }

    let Ok(html) = resp.text().await else {
        return Vec::new();
    };

    parse_brave_html(&html, 6)
}

fn parse_brave_html(html: &str, limit: usize) -> Vec<WebHit> {
    let mut hits = Vec::new();
    let marker = if html.contains("data-type=\"web\"") {
        "data-type=\"web\""
    } else if html.contains("class=\"snippet ") {
        "class=\"snippet "
    } else {
        return hits;
    };

    let mut rest = html;
    while hits.len() < limit {
        let Some(pos) = rest.find(marker) else {
            break;
        };
        let after = &rest[pos + marker.len()..];
        let boundary = after.find(marker).unwrap_or_else(|| after.len().min(6000));
        let block = &after[..boundary];

        if let Some((url, anchor_title)) = extract_first_external_link(block, "brave.com") {
            let title = extract_class_text(block, "snippet-title")
                .or_else(|| extract_class_text(block, "title"))
                .filter(|t| !t.is_empty())
                .unwrap_or(anchor_title);

            let snippet = extract_class_text(block, "snippet-description")
                .or_else(|| extract_class_text(block, "snippet-content"))
                .or_else(|| extract_class_text(block, "generic-snippet"))
                .unwrap_or_default();

            if !title.is_empty() && !snippet.is_empty() {
                hits.push(WebHit {
                    title,
                    url,
                    snippet,
                    engine: "Brave",
                });
            }
        }

        rest = &after[boundary..];
    }

    hits
}

fn extract_first_external_link(block: &str, skip_domain: &str) -> Option<(String, String)> {
    let mut cursor = block;
    while let Some(a_idx) = cursor.find("<a ") {
        let after_a = &cursor[a_idx + 3..];
        let Some(gt_idx) = after_a.find('>') else {
            break;
        };
        let tag_attrs = &after_a[..gt_idx];
        let after_gt = &after_a[gt_idx + 1..];

        if let Some(href) = extract_attr_value(tag_attrs, "href") {
            let clean_url = unescape_xml_url(&href);
            if (clean_url.starts_with("https://") || clean_url.starts_with("http://"))
                && !clean_url.contains(skip_domain)
            {
                let end_a = after_gt
                    .find("</a>")
                    .unwrap_or_else(|| after_gt.len().min(300));
                let text = clean_html_text(truncate_str_safe(&after_gt[..end_a], 240));
                return Some((clean_url, text));
            }
        }
        cursor = after_gt;
    }
    None
}

fn extract_class_text(block: &str, class_needle: &str) -> Option<String> {
    let idx = block.find(class_needle)?;
    let after_class = &block[idx + class_needle.len()..];
    let gt = after_class.find('>')?;
    let body = &after_class[gt + 1..];
    let raw = match body
        .find("</div>")
        .or_else(|| body.find("</p>"))
        .or_else(|| body.find("</span>"))
        .or_else(|| body.find("</a>"))
    {
        Some(end_idx) => &body[..end_idx],
        None => truncate_str_safe(body, 420),
    };
    let cleaned = clean_html_text(raw);
    if cleaned.is_empty() {
        None
    } else {
        Some(cleaned)
    }
}

fn extract_attr_value(attrs: &str, attr_name: &str) -> Option<String> {
    let pat_dq = format!("{attr_name}=\"");
    if let Some(idx) = attrs.find(&pat_dq) {
        let rest = &attrs[idx + pat_dq.len()..];
        let end = rest.find('"')?;
        return Some(rest[..end].to_string());
    }
    let pat_sq = format!("{attr_name}='");
    if let Some(idx) = attrs.find(&pat_sq) {
        let rest = &attrs[idx + pat_sq.len()..];
        let end = rest.find('\'')?;
        return Some(rest[..end].to_string());
    }
    None
}

async fn fetch_duckduckgo_results(http: &reqwest::Client, query: &str) -> Vec<WebHit> {
    let form_body = format!("q={}&b=&kl=us-en", url_encode(query));
    let Ok(resp) = http
        .post("https://html.duckduckgo.com/html/")
        .header("User-Agent", BROWSER_USER_AGENT)
        .header("Content-Type", "application/x-www-form-urlencoded")
        .header("Referer", "https://html.duckduckgo.com/")
        .header("Accept-Language", "en-US,en;q=0.9")
        .body(form_body)
        .timeout(Duration::from_millis(4500))
        .send()
        .await
    else {
        return Vec::new();
    };

    if resp.status() != reqwest::StatusCode::OK {
        return Vec::new();
    }

    let Ok(html) = resp.text().await else {
        return Vec::new();
    };

    if html.contains("anomaly-modal") || html.contains("challenge-form") {
        return Vec::new();
    }

    parse_ddg_html(&html, 5)
}

fn parse_ddg_html(html: &str, limit: usize) -> Vec<WebHit> {
    let mut results = Vec::new();
    let mut cursor = html;

    while results.len() < limit {
        let Some(a_idx) = cursor.find("result__a") else {
            break;
        };
        let tag_search_start = cursor[..a_idx].rfind("<a ").unwrap_or(a_idx);
        let from_tag = &cursor[tag_search_start..];
        let Some(tag_close) = from_tag.find('>') else {
            break;
        };
        let open_attrs = &from_tag[..tag_close];
        let raw_href = extract_attr_value(open_attrs, "href").unwrap_or_default();
        let resolved_url = decode_ddg_redirect_url(&raw_href);

        let after_open = &from_tag[tag_close + 1..];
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
                    None => truncate_str_safe(s_body, 380),
                };
                snippet = clean_html_text(raw_slice);
            }
        }

        if !title.is_empty() && !snippet.is_empty() {
            results.push(WebHit {
                title,
                url: resolved_url,
                snippet,
                engine: "Web",
            });
        }

        cursor = rest;
    }

    results
}

fn decode_ddg_redirect_url(raw_href: &str) -> String {
    let unescaped = unescape_xml_url(raw_href);
    if let Some(idx) = unescaped.find("uddg=") {
        let after = &unescaped[idx + 5..];
        let encoded_target = after.split('&').next().unwrap_or(after);
        return percent_decode(encoded_target);
    }
    if unescaped.starts_with("//") {
        return format!("https:{unescaped}");
    }
    unescaped
}

async fn fetch_wikipedia_knowledge(
    http: &reqwest::Client,
    raw_query: &str,
    entity_query: &str,
    web_hits: &[WebHit],
) -> Option<WikiKnowledge> {
    let mut candidate_titles: Vec<String> = Vec::new();

    for hit in web_hits {
        if let Some(slug_title) = extract_wikipedia_title_from_url(&hit.url) {
            push_unique_ci(&mut candidate_titles, slug_title);
        }
    }

    for hit in web_hits.iter().take(3) {
        if let Some(hint) = extract_leading_title_hint(&hit.title) {
            if let Some(found) = search_wikipedia_titles(http, &hint, 2)
                .await
                .into_iter()
                .next()
            {
                push_unique_ci(&mut candidate_titles, found);
                break;
            }
        }
    }

    for t in search_wikipedia_titles(http, entity_query, 3).await {
        push_unique_ci(&mut candidate_titles, t);
    }

    let words: Vec<&str> = entity_query.split_whitespace().collect();
    if candidate_titles.is_empty() && words.len() == 2 && words[0].len() <= 6 && words[1].len() <= 6
    {
        let joined_s = format!("{}s{}", words[0], words[1]);
        for t in search_wikipedia_titles(http, &joined_s, 2).await {
            push_unique_ci(&mut candidate_titles, t);
        }
    }

    if candidate_titles.is_empty() && raw_query != entity_query {
        for t in search_wikipedia_titles(http, raw_query, 2).await {
            push_unique_ci(&mut candidate_titles, t);
        }
    }

    for candidate in candidate_titles.into_iter().take(3) {
        if let Some(knowledge) = fetch_wikipedia_section0(http, &candidate).await {
            let lead_lower = knowledge.lead_summary.to_ascii_lowercase();
            let is_disambig = knowledge.infobox_facts.is_empty()
                && (lead_lower.contains("may refer to:")
                    || lead_lower.contains("most commonly refers to:"));
            if !is_disambig {
                return Some(knowledge);
            }
        }
    }

    None
}

fn push_unique_ci(vec: &mut Vec<String>, item: String) {
    let trimmed = item.trim();
    if trimmed.is_empty() {
        return;
    }
    if !vec.iter().any(|existing| existing.eq_ignore_ascii_case(trimmed)) {
        vec.push(trimmed.to_string());
    }
}

fn extract_wikipedia_title_from_url(url: &str) -> Option<String> {
    let idx = url.find("en.wikipedia.org/wiki/")?;
    let after = &url[idx + "en.wikipedia.org/wiki/".len()..];
    let slug = after.split(&['?', '#'][..]).next().unwrap_or(after).trim();
    if slug.is_empty() {
        return None;
    }
    let decoded = percent_decode(slug).replace('_', " ");
    let blocked_prefixes = [
        "File:",
        "Category:",
        "Special:",
        "Help:",
        "Talk:",
        "Portal:",
        "Wikipedia:",
        "Template:",
    ];
    if blocked_prefixes.iter().any(|p| decoded.starts_with(p)) {
        return None;
    }
    Some(decoded)
}

fn extract_leading_title_hint(web_title: &str) -> Option<String> {
    let mut base = web_title.trim();
    for sep in [" - ", " | ", " — ", " – ", " :: "] {
        if let Some(pos) = base.find(sep) {
            base = &base[..pos];
            break;
        }
    }
    if let Some(paren) = base.find(" (") {
        base = &base[..paren];
    }
    let cleaned = base.trim();
    let wc = cleaned.split_whitespace().count();
    if cleaned.len() >= 3 && (1..=7).contains(&wc) {
        Some(cleaned.to_string())
    } else {
        None
    }
}

async fn search_wikipedia_titles(
    http: &reqwest::Client,
    query: &str,
    limit: usize,
) -> Vec<String> {
    let url = format!(
        "https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch={}&srenablerewrites=1&srinfo=totalhits|suggestion|rewrittenquery&srlimit={}&utf8=1&format=json",
        url_encode(query),
        limit
    );

    let Ok(resp) = http
        .get(&url)
        .header("User-Agent", WIKIMEDIA_USER_AGENT)
        .header("Api-User-Agent", WIKIMEDIA_USER_AGENT)
        .timeout(Duration::from_millis(4500))
        .send()
        .await
    else {
        return Vec::new();
    };

    let Ok(data) = resp.json::<Value>().await else {
        return Vec::new();
    };

    let mut titles: Vec<String> = data["query"]["search"]
        .as_array()
        .map(|arr| {
            arr.iter()
                .filter_map(|item| item["title"].as_str().map(|s| s.trim().to_string()))
                .filter(|s| !s.is_empty())
                .collect()
        })
        .unwrap_or_default();

    if titles.is_empty() {
        if let Some(suggestion) = data["query"]["searchinfo"]["suggestion"].as_str() {
            let clean_sug = clean_html_text(suggestion);
            if !clean_sug.is_empty() && !clean_sug.eq_ignore_ascii_case(query) {
                let retry_url = format!(
                    "https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch={}&srlimit={}&utf8=1&format=json",
                    url_encode(&clean_sug),
                    limit
                );
                if let Ok(r2) = http
                    .get(&retry_url)
                    .header("User-Agent", WIKIMEDIA_USER_AGENT)
                    .header("Api-User-Agent", WIKIMEDIA_USER_AGENT)
                    .timeout(Duration::from_millis(4000))
                    .send()
                    .await
                {
                    if let Ok(d2) = r2.json::<Value>().await {
                        if let Some(arr) = d2["query"]["search"].as_array() {
                            for item in arr {
                                if let Some(t) = item["title"].as_str() {
                                    push_unique_ci(&mut titles, t.to_string());
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    titles
}

async fn fetch_wikipedia_section0(http: &reqwest::Client, title: &str) -> Option<WikiKnowledge> {
    let url = format!(
        "https://en.wikipedia.org/w/api.php?action=parse&page={}&section=0&prop=text&redirects=1&format=json&formatversion=2",
        url_encode(title)
    );

    let resp = http
        .get(&url)
        .header("User-Agent", WIKIMEDIA_USER_AGENT)
        .header("Api-User-Agent", WIKIMEDIA_USER_AGENT)
        .timeout(Duration::from_millis(4500))
        .send()
        .await
        .ok()?;

    if !resp.status().is_success() {
        return None;
    }

    let data: Value = resp.json().await.ok()?;
    let resolved_title = data["parse"]["title"]
        .as_str()
        .unwrap_or(title)
        .trim()
        .to_string();
    let raw_html = data["parse"]["text"].as_str()?;

    let (infobox_facts, lead_summary) = parse_wikipedia_section0_html(raw_html);
    if infobox_facts.is_empty() && lead_summary.is_empty() {
        return None;
    }

    Some(WikiKnowledge {
        title: resolved_title,
        infobox_facts,
        lead_summary,
    })
}

fn parse_wikipedia_section0_html(raw_html: &str) -> (Vec<(String, String)>, String) {
    let no_styles = remove_tag_blocks(raw_html, "style");
    let no_scripts = remove_tag_blocks(&no_styles, "script");
    let cleaned_html = remove_tag_blocks(&no_scripts, "sup");

    let mut infobox_facts = Vec::new();
    let mut prose_source = cleaned_html.clone();

    if let Some((ibo_start, ibo_end)) = find_infobox_table_span(&cleaned_html) {
        let infobox_html = &cleaned_html[ibo_start..ibo_end];
        infobox_facts = parse_infobox_rows(infobox_html, 15);
        prose_source = format!("{}{}", &cleaned_html[..ibo_start], &cleaned_html[ibo_end..]);
    }

    let lower_prose = prose_source.to_ascii_lowercase();
    let mut paragraphs = Vec::new();
    let mut total_chars = 0usize;
    let mut pos = 0usize;

    while let Some(rel_p) = lower_prose[pos..].find("<p") {
        let abs_p = pos + rel_p;
        let Some(rel_gt) = lower_prose[abs_p..].find('>') else {
            break;
        };
        let content_start = abs_p + rel_gt + 1;
        let Some(rel_end_p) = lower_prose[content_start..].find("</p>") else {
            break;
        };
        let content_end = content_start + rel_end_p;
        let para_text = clean_html_text(&prose_source[content_start..content_end]);

        if para_text.len() >= 30 {
            total_chars += para_text.len();
            paragraphs.push(para_text);
            if total_chars >= 1350 || paragraphs.len() >= 3 {
                break;
            }
        }
        pos = content_end + 4;
    }

    (infobox_facts, paragraphs.join(" "))
}

fn find_infobox_table_span(html: &str) -> Option<(usize, usize)> {
    let lower = html.to_ascii_lowercase();
    let mut search_pos = 0usize;

    while let Some(rel_tbl) = lower[search_pos..].find("<table") {
        let tbl_start = search_pos + rel_tbl;
        let Some(rel_gt) = lower[tbl_start..].find('>') else {
            break;
        };
        let open_tag = &lower[tbl_start..tbl_start + rel_gt + 1];
        if open_tag.contains("infobox") {
            let mut depth = 1usize;
            let mut cursor = tbl_start + rel_gt + 1;
            while depth > 0 && cursor < lower.len() {
                let next_open = lower[cursor..].find("<table");
                let next_close = lower[cursor..].find("</table>");
                match (next_open, next_close) {
                    (Some(o), Some(c)) if o < c => {
                        depth += 1;
                        cursor += o + 6;
                    }
                    (_, Some(c)) => {
                        depth -= 1;
                        cursor += c + 8;
                        if depth == 0 {
                            return Some((tbl_start, cursor));
                        }
                    }
                    _ => break,
                }
            }
        }
        search_pos = tbl_start + rel_gt + 1;
    }
    None
}

fn parse_infobox_rows(infobox_html: &str, max_rows: usize) -> Vec<(String, String)> {
    let lower = infobox_html.to_ascii_lowercase();
    let mut rows = Vec::new();
    let mut pos = 0usize;

    while rows.len() < max_rows {
        let Some(rel_tr) = lower[pos..].find("<tr") else {
            break;
        };
        let tr_start = pos + rel_tr;
        let Some(rel_end_tr) = lower[tr_start..].find("</tr>") else {
            break;
        };
        let tr_end = tr_start + rel_end_tr;
        let row_orig = &infobox_html[tr_start..tr_end];
        let row_lower = &lower[tr_start..tr_end];

        if let (Some(th_s), Some(th_e), Some(td_s), Some(td_e)) = (
            row_lower.find("<th"),
            row_lower.find("</th>"),
            row_lower.find("<td"),
            row_lower.find("</td>"),
        ) {
            if th_s < th_e && td_s < td_e {
                let th_gt = row_lower[th_s..th_e].find('>').map(|i| th_s + i + 1);
                let td_gt = row_lower[td_s..td_e].find('>').map(|i| td_s + i + 1);

                if let (Some(k_start), Some(v_start)) = (th_gt, td_gt) {
                    let key = clean_html_text(&row_orig[k_start..th_e]);
                    let val = clean_cell_with_separators(&row_orig[v_start..td_e]);

                    if !key.is_empty() && !val.is_empty() && key.len() <= 42 {
                        let short_val = truncate_str_safe(&val, 260).to_string();
                        rows.push((key, short_val));
                    }
                }
            }
        }

        pos = tr_end + 5;
    }

    rows
}

fn clean_cell_with_separators(cell_html: &str) -> String {
    let mut spaced = String::with_capacity(cell_html.len() + 32);
    let bytes = cell_html.as_bytes();
    let mut i = 0usize;

    while i < bytes.len() {
        if bytes[i] == b'<' {
            if let Some(rel_gt) = cell_html[i..].find('>') {
                let tag_inner = cell_html[i + 1..i + rel_gt].trim().to_ascii_lowercase();
                if tag_inner.starts_with("br")
                    || tag_inner.starts_with("/li")
                    || tag_inner.starts_with("/p")
                    || tag_inner.starts_with("/div")
                {
                    spaced.push_str(" ; ");
                } else {
                    spaced.push(' ');
                }
                i += rel_gt + 1;
                continue;
            }
        }
        let ch = cell_html[i..].chars().next().unwrap_or(' ');
        spaced.push(ch);
        i += ch.len_utf8();
    }

    let cleaned = clean_html_text(&spaced);
    cleaned
        .split(';')
        .map(|part| part.trim())
        .filter(|part| !part.is_empty())
        .collect::<Vec<_>>()
        .join("; ")
}

async fn fetch_top_organic_page_excerpt(
    http: &reqwest::Client,
    web_hits: &[WebHit],
) -> Option<(String, String)> {
    let skip_hosts = [
        "wikipedia.org",
        "youtube.com",
        "youtu.be",
        "instagram.com",
        "facebook.com",
        "twitter.com",
        "x.com",
        "tiktok.com",
        "reddit.com",
    ];

    let candidate_url = web_hits
        .iter()
        .map(|h| h.url.trim())
        .find(|u| {
            (u.starts_with("https://") || u.starts_with("http://"))
                && !skip_hosts.iter().any(|h| u.contains(h))
        })?;

    let resp = http
        .get(candidate_url)
        .header("User-Agent", BROWSER_USER_AGENT)
        .header("Accept", "text/html,application/xhtml+xml")
        .timeout(Duration::from_millis(3500))
        .send()
        .await
        .ok()?;

    if !resp.status().is_success() {
        return None;
    }

    let raw_html = resp.text().await.ok()?;
    let s1 = remove_tag_blocks(&raw_html, "script");
    let s2 = remove_tag_blocks(&s1, "style");
    let s3 = remove_tag_blocks(&s2, "nav");
    let s4 = remove_tag_blocks(&s3, "footer");
    let s5 = remove_tag_blocks(&s4, "header");
    let plain = clean_html_text(&s5);

    if plain.len() < 120 {
        return None;
    }

    let excerpt: String = plain.chars().take(900).collect();
    Some((candidate_url.to_string(), excerpt))
}

// ---------------- NEWS, WEBPAGE READER, CURRENCY, UNITS, DICTIONARY & MULTI-DAY WEATHER ----------------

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

    let Ok(resp) = http
        .get(&feed_url)
        .header("User-Agent", BROWSER_USER_AGENT)
        .timeout(Duration::from_millis(4500))
        .send()
        .await
    else {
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
    let headlines = fetch_news_items(http, trimmed, 7).await;
    if headlines.is_empty() {
        return "Could not reach live news feed (computer may be offline).".to_string();
    }

    let mut headline_text_only = String::new();
    let mut out = String::new();
    for (title, pub_date, source) in &headlines {
        headline_text_only.push_str(title);
        headline_text_only.push(' ');
        out.push_str(&format!(
            "- {title} ({source} — article published: {pub_date})\n"
        ));
    }

    let notes = extract_and_annotate_dates(&headline_text_only);
    if notes.is_empty() {
        format!("Latest Headlines:\n{out}")
    } else {
        format!(
            "Timeline check:\n{}\nLatest Headlines:\n{}",
            notes.join("\n"),
            out
        )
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

async fn run_read_webpage(http: &reqwest::Client, url: &str) -> String {
    let trimmed = url.trim();
    if !(trimmed.starts_with("http://") || trimmed.starts_with("https://")) {
        return json!({ "error": "Please provide a full http:// or https:// URL." }).to_string();
    }

    let Ok(resp) = http
        .get(trimmed)
        .header("User-Agent", BROWSER_USER_AGENT)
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
    let lower = html.to_ascii_lowercase();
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

async fn run_weather(http: &reqwest::Client, city: &str, days: u64) -> String {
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
        "https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}&current=temperature_2m,apparent_temperature,relative_humidity_2m,wind_speed_10m,weather_code&daily=weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max&forecast_days={days}&timezone=auto"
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
    let code = cur["weather_code"].as_i64().unwrap_or(-1);

    let mut daily_forecast = Vec::new();
    if let Some(dates) = wx_json["daily"]["time"].as_array() {
        for (i, d_val) in dates.iter().enumerate() {
            let date_str = d_val.as_str().unwrap_or("");
            let hi_c = wx_json["daily"]["temperature_2m_max"][i]
                .as_f64()
                .unwrap_or(temp_c);
            let lo_c = wx_json["daily"]["temperature_2m_min"][i]
                .as_f64()
                .unwrap_or(temp_c);
            let rain_pct = wx_json["daily"]["precipitation_probability_max"][i]
                .as_i64()
                .unwrap_or(0);
            let d_code = wx_json["daily"]["weather_code"][i].as_i64().unwrap_or(code);
            daily_forecast.push(json!({
                "date": date_str,
                "condition": describe_wmo_code(d_code),
                "high_low": format!("{hi_c:.1} °C / {lo_c:.1} °C"),
                "rain_chance_percent": rain_pct
            }));
        }
    }

    json!({
        "location": format!("{name}, {country}"),
        "current_condition": describe_wmo_code(code),
        "current_temperature": format!("{temp_c:.1} °C ({temp_f:.1} °F)"),
        "humidity_percent": cur["relative_humidity_2m"].as_i64().unwrap_or(0),
        "wind_kmh": cur["wind_speed_10m"].as_f64().unwrap_or(0.0),
        "daily_forecast": daily_forecast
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

// ---------------- URL, HTML & MATH UTILITIES ----------------

fn truncate_str_safe(s: &str, max_chars: usize) -> &str {
    match s.char_indices().nth(max_chars) {
        Some((byte_idx, _)) => &s[..byte_idx],
        None => s,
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

fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;

    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            let h1 = (bytes[i + 1] as char).to_digit(16);
            let h2 = (bytes[i + 2] as char).to_digit(16);
            if let (Some(d1), Some(d2)) = (h1, h2) {
                out.push(((d1 << 4) | d2) as u8);
                i += 3;
                continue;
            }
        } else if bytes[i] == b'+' {
            out.push(b' ');
            i += 1;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }

    String::from_utf8_lossy(&out).into_owned()
}

fn unescape_xml_url(raw: &str) -> String {
    raw.trim()
        .replace("&amp;", "&")
        .replace("&#38;", "&")
        .replace("&quot;", "\"")
}

fn strip_raw_tags(input: &str) -> String {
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
    out
}

fn clean_html_text(input: &str) -> String {
    let pass1 = strip_raw_tags(input);
    let decoded = pass1
        .replace("&quot;", "\"")
        .replace("&amp;", "&")
        .replace("&#x27;", "'")
        .replace("&#39;", "'")
        .replace("&#039;", "'")
        .replace("&apos;", "'")
        .replace("&#160;", " ")
        .replace("&nbsp;", " ")
        .replace("&ndash;", "-")
        .replace("&#8211;", "-")
        .replace("&mdash;", "—")
        .replace("&#8212;", "—")
        .replace("&lt;", "<")
        .replace("&gt;", ">");

    let pass2 = if decoded.contains('<') && decoded.contains('>') {
        strip_raw_tags(&decoded)
    } else {
        decoded
    };

    pass2.split_whitespace().collect::<Vec<_>>().join(" ")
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
