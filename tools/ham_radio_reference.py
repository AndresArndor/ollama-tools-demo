"""Small, offline reference for common amateur-radio operating shorthand."""

import re


SCHEMA = {
    "type": "function",
    "function": {
        "name": "ham_radio_reference",
        "description": (
            "Looks up common amateur-radio abbreviations, Q signals, Morse prosigns, "
            "signal-report terms, and operating shorthand. Use it for terms such as CQ, "
            "QRZ, DE, QTH, QSL, RST, 73, simplex, or split."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": (
                        "One or more terms or a short topic. Omit to return a compact starter list."
                    ),
                }
            },
            "required": [],
            "additionalProperties": False,
        },
    },
}


def _entry(term, meaning, usage, category="operating", aliases=()):
    return {"term": term, "meaning": meaning, "usage": usage,
            "category": category, "aliases": tuple(aliases)}


_ENTRIES = (
    _entry("CQ", "Calling any station", "A general call inviting any station to reply."),
    _entry("CQ DX", "Calling distant stations", "A CQ specifically seeking long-distance contacts.", aliases=("DX CQ",)),
    _entry("QRZ", "Who is calling me?", "Used when a caller's identity or callsign was not copied.", "Q signal"),
    _entry("DE", "From / this is", "Precedes the sending station's callsign; especially common in Morse."),
    _entry("K", "Invitation to transmit", "Morse prosign meaning any station may reply.", "prosign"),
    _entry("KN", "Named station only may transmit", "Morse prosign inviting only the station being worked.", "prosign"),
    _entry("AR", "End of message", "Morse prosign sent as one character, without a gap between letters.", "prosign"),
    _entry("SK", "End of contact or work", "Morse prosign sent as one character; indicates the exchange is finished.", "prosign", ("VA",)),
    _entry("QTH", "Station location", "As a question: What is your location? As a statement: My location is …", "Q signal"),
    _entry("QSL", "Acknowledgement or confirmation", "As a question asks whether reception is confirmed; also means a contact-confirmation card or record.", "Q signal"),
    _entry("QSO", "A radio contact", "A completed or ongoing two-way amateur-radio communication.", "Q signal", ("contact",)),
    _entry("QRM", "Man-made interference", "Interference from other stations or electrical sources.", "Q signal"),
    _entry("QRN", "Natural or atmospheric noise", "Static such as that caused by thunderstorms.", "Q signal"),
    _entry("QSB", "Signal fading", "Variation in received signal strength over time.", "Q signal"),
    _entry("QSY", "Change frequency", "A request or statement that operation is moving to another frequency.", "Q signal"),
    _entry("QRT", "Stop transmitting", "A request or statement that a station is closing down or ceasing transmission.", "Q signal"),
    _entry("QRL", "Frequency is busy", "Often sent as QRL? before transmitting to ask whether a frequency is in use.", "Q signal"),
    _entry("QRS", "Send more slowly", "Requests a lower Morse sending speed.", "Q signal"),
    _entry("QRQ", "Send faster", "Requests a higher Morse sending speed.", "Q signal"),
    _entry("QRP", "Reduce power / low-power operation", "Commonly refers to operating with low transmitter power.", "Q signal"),
    _entry("QRO", "Increase power / high-power operation", "Requests increased transmitter power or describes higher-power operation.", "Q signal"),
    _entry("RST", "Readability, strength, tone report", "Usually three digits for Morse and two for voice, where tone is omitted.", "signal report"),
    _entry("59", "Perfect readability and very strong signal", "A common voice report: readability 5, strength 9.", "signal report", ("five nine",)),
    _entry("599", "Perfect readability, very strong signal, pure tone", "A common Morse report: readability 5, strength 9, tone 9.", "signal report", ("five nine nine",)),
    _entry("73", "Best regards", "A customary sign-off; say or send '73', not '73s'.", "courtesy"),
    _entry("88", "Love and kisses", "A traditional affectionate sign-off.", "courtesy"),
    _entry("OM", "Male radio operator", "Traditional address meaning 'old man', regardless of age.", "operator"),
    _entry("YL", "Female radio operator", "Traditional address meaning 'young lady', regardless of age.", "operator"),
    _entry("DX", "Long-distance communication", "A distant station or the pursuit of distant contacts."),
    _entry("RAGCHEW", "A long informal conversation", "A relaxed on-air chat rather than a brief exchange."),
    _entry("ELMER", "An experienced mentor", "An operator who helps someone learn amateur radio.", "operator"),
    _entry("NET", "An organized on-air gathering", "Stations meet on a frequency under a defined purpose or net control."),
    _entry("PILEUP", "Many stations calling one station", "Common when a rare or desirable station is on the air."),
    _entry("SIMPLEX", "Transmit and receive on one frequency", "Direct station-to-station operation without a repeater frequency pair.", "mode"),
    _entry("DUPLEX", "Transmit and receive on different frequencies", "Used by repeaters and some other linked operations.", "mode"),
    _entry("SPLIT", "Station transmits and listens on different frequencies", "The sought station announces where it is listening; callers transmit there.", "mode"),
    _entry("REPEATER", "Station that retransmits received signals", "Usually receives on one frequency and transmits on another to extend coverage.", "equipment"),
)

_STARTER_TERMS = ("CQ", "QRZ", "DE", "QTH", "QSL", "QSO", "QRM", "QRN", "RST", "73")
_MAX_QUERY_CHARS = 160
_MAX_RESULTS = 16


def _public(entry):
    return {key: value for key, value in entry.items() if key != "aliases"}


def _tokens(text):
    return re.findall(r"[A-Z0-9]+", str(text).upper())


def execute(query: str = "") -> dict:
    if not isinstance(query, str):
        return {"ok": False, "error": "query must be a string"}
    query = query.strip()
    if len(query) > _MAX_QUERY_CHARS:
        return {"ok": False, "error": f"query exceeds {_MAX_QUERY_CHARS} characters"}
    if not query:
        wanted = set(_STARTER_TERMS)
        return {"ok": True, "query": "", "match_type": "starter_list",
                "entries": [_public(item) for item in _ENTRIES if item["term"] in wanted]}

    normalized = " ".join(_tokens(query))
    query_tokens = set(_tokens(query))
    exact = []
    for item in _ENTRIES:
        names = (item["term"],) + item["aliases"]
        if any(normalized == " ".join(_tokens(name)) for name in names):
            exact.append(item)
    if exact:
        matches = exact
        match_type = "exact"
    else:
        matches = []
        for item in _ENTRIES:
            names = (item["term"],) + item["aliases"]
            named_in_query = any(set(_tokens(name)) <= query_tokens for name in names)
            searchable = " ".join((item["term"], item["meaning"], item["usage"], item["category"], *item["aliases"])).casefold()
            if named_in_query or all(word.casefold() in searchable for word in _tokens(query)):
                matches.append(item)
        match_type = "search"

    return {"ok": True, "query": query, "match_type": match_type,
            "entries": [_public(item) for item in matches[:_MAX_RESULTS]],
            "truncated": len(matches) > _MAX_RESULTS,
            **({"note": "No glossary match; the term may be uncommon, regional, or misspelled."}
               if not matches else {})}
