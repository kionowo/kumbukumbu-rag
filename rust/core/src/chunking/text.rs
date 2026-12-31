//! Where a text may be cut.
//!
//! Every chunk is a slice of the text it came from: nothing is rewritten, so
//! "3.14" stays "3.14" and a question keeps its question mark. Sizes are counted
//! in characters, never in bytes.

/// A stretch of the text, with its position in characters as well.
#[derive(Debug, Clone, Copy)]
pub(super) struct Span {
    pub start: usize,
    pub end: usize,
    char_start: usize,
    char_end: usize,
    /// The first and the last sentence it holds, counted from 0.
    pub first: usize,
    pub last: usize,
}

impl Span {
    fn chars(&self) -> usize {
        self.char_end - self.char_start
    }

    /// From the start of `self` to the end of `next`.
    fn up_to(&self, next: &Span) -> Span {
        Span {
            end: next.end,
            char_end: next.char_end,
            last: next.last,
            ..*self
        }
    }

    pub fn of<'t>(&self, text: &'t str) -> &'t str {
        &text[self.start..self.end]
    }
}

/// Ends a sentence when a space, or the end of the text, follows: the points of
/// "3.14" and "www.example.com" do not.
fn ends_before_space(c: char) -> bool {
    matches!(c, '.' | '!' | '?' | '…')
}

/// Ends a sentence whatever follows: these scripts put no space after it.
fn always_ends(c: char) -> bool {
    matches!(c, '。' | '！' | '？' | '｡' | '।' | '؟' | '۔')
}

fn closes(c: char) -> bool {
    matches!(
        c,
        '"' | '\'' | '”' | '’' | '»' | ')' | ']' | '}' | '」' | '』' | '）'
    )
}

/// Whether the sentence ends after what has been read of it.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Stop {
    No,
    IfSpace,
    Here,
}

/// The sentences of `text`, without the space around them. A blank line ends one
/// too, as a title has no full stop.
pub(super) fn sentences(text: &str) -> Vec<Span> {
    let mut found: Vec<Span> = Vec::new();
    let mut close = |start: (usize, usize), end: (usize, usize)| {
        let index = found.len();
        found.push(Span {
            start: start.0,
            end: end.0,
            char_start: start.1,
            char_end: end.1,
            first: index,
            last: index,
        });
    };

    // (byte, character) where the current sentence starts, and just after its
    // last character that is not a space.
    let mut start: Option<(usize, usize)> = None;
    let mut end = (0, 0);
    let mut stop = Stop::No;
    let mut newline = false;

    for (at, (byte, c)) in text.char_indices().enumerate() {
        if c.is_whitespace() {
            let blank_line = c == '\n' && newline;
            newline |= c == '\n';
            if stop != Stop::No || blank_line {
                if let Some(begin) = start.take() {
                    close(begin, end);
                }
                stop = Stop::No;
            }
            continue;
        }
        newline = false;
        let next = if always_ends(c) {
            Stop::Here
        } else if ends_before_space(c) {
            stop.max(Stop::IfSpace)
        } else if closes(c) {
            stop
        } else {
            Stop::No
        };
        if stop == Stop::Here && next == Stop::No {
            if let Some(begin) = start.take() {
                close(begin, end);
            }
        }
        stop = next;
        start.get_or_insert((byte, at));
        end = (byte + c.len_utf8(), at + 1);
    }
    if let Some(begin) = start {
        close(begin, end);
    }
    found
}

/// The paragraphs of `text`: what blank lines separate, without the space around.
pub(super) fn paragraphs(text: &str) -> Vec<&str> {
    let mut found = Vec::new();
    let mut start = 0;
    let mut newline: Option<usize> = None;
    for (byte, c) in text.char_indices() {
        if c == '\n' {
            if newline.is_some() {
                found.push(&text[start..byte]);
                start = byte;
            }
            newline = Some(byte);
        } else if !c.is_whitespace() {
            newline = None;
        }
    }
    found.push(&text[start..]);
    found
        .into_iter()
        .map(str::trim)
        .filter(|p| !p.is_empty())
        .collect()
}

/// Cut `span` after at most `room` characters: at a line end in the second half
/// if there is one, else between two words, else — only if `anywhere` — inside
/// one. `None` when it cannot be cut there.
fn cut(text: &str, span: &Span, room: usize, anywhere: bool) -> Option<(Span, Span)> {
    let (mut line, mut word, mut hard) = (None, None, None);
    for (n, (byte, c)) in span.of(text).char_indices().enumerate() {
        let here = (span.start + byte, span.char_start + n);
        if c == '\n' && n > room / 2 && n <= room {
            line = Some(here);
        } else if c.is_whitespace() && n > 0 && n <= room {
            word = Some(here);
        }
        if n == room {
            hard = Some(here);
            break;
        }
    }
    let at = line.or(word).or(if anywhere { hard } else { None })?;

    let head = &text[span.start..at.0];
    let tail = &text[at.0..span.end];
    let skipped = tail.chars().take_while(|c| c.is_whitespace()).count();
    let trailing = head.chars().rev().take_while(|c| c.is_whitespace()).count();
    Some((
        Span {
            end: span.start + head.trim_end().len(),
            char_end: at.1 - trailing,
            ..*span
        },
        Span {
            start: span.end - tail.trim_start().len(),
            char_start: at.1 + skipped,
            ..*span
        },
    ))
}

/// Put `sentences` together into chunks of at most `max` characters, always.
/// A chunk stops before a sentence that does not fit, or before one that
/// `breaks` says starts something else; while it is under `min`, it goes on
/// with the words of that sentence that fit.
pub(super) fn pack(
    text: &str,
    sentences: &[Span],
    min: usize,
    max: usize,
    breaks: impl Fn(usize) -> bool,
) -> Vec<Span> {
    let mut chunks = Vec::new();
    let mut current: Option<Span> = None;
    for sentence in sentences {
        if let Some(c) = current {
            if c.chars() >= min && breaks(sentence.first) {
                chunks.push(c);
                current = None;
            }
        }
        let mut rest = *sentence;
        loop {
            let Some(c) = current else {
                if rest.chars() <= max {
                    current = Some(rest);
                    break;
                }
                let Some((head, tail)) = cut(text, &rest, max, true) else {
                    current = Some(rest);
                    break;
                };
                chunks.push(head);
                rest = tail;
                continue;
            };
            let together = c.up_to(&rest);
            if together.chars() <= max {
                current = Some(together);
                break;
            }
            let room = max.saturating_sub(rest.char_start - c.char_start);
            match cut(text, &rest, room, false).filter(|_| c.chars() < min) {
                Some((head, tail)) => {
                    chunks.push(c.up_to(&head));
                    rest = tail;
                }
                None => chunks.push(c),
            }
            current = None;
        }
    }
    chunks.extend(current);
    chunks
}

/// `span`, started up to `overlap` characters earlier, at the start of a word.
pub(super) fn with_overlap<'t>(text: &'t str, span: &Span, overlap: usize) -> &'t str {
    let before = &text[..span.start];
    let Some((from, _)) = before.char_indices().rev().take(overlap).last() else {
        return span.of(text);
    };
    let in_a_word = !before[from..].starts_with(char::is_whitespace)
        && before[..from]
            .chars()
            .next_back()
            .is_some_and(|c| !c.is_whitespace());
    let start = if in_a_word {
        // No space in it: a script that has none, taken as it is.
        before[from..]
            .find(char::is_whitespace)
            .map_or(from, |space| from + space)
    } else {
        from
    };
    text[start..span.end].trim_start()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cut_up(text: &str) -> Vec<&str> {
        sentences(text).iter().map(|s| s.of(text)).collect()
    }

    #[test]
    fn a_sentence_keeps_its_text() {
        assert_eq!(
            cut_up("It costs 3.14 euros. See www.example.com! \"Really?\" Yes…"),
            [
                "It costs 3.14 euros.",
                "See www.example.com!",
                "\"Really?\"",
                "Yes…"
            ]
        );
        assert_eq!(
            cut_up("Title\n\nBody goes on\nhere. End"),
            ["Title", "Body goes on\nhere.", "End"]
        );
        assert_eq!(cut_up("Titre\r\n\r\nTexte"), ["Titre", "Texte"]);
        assert_eq!(
            cut_up("今天天气很好。你好吗？「好。」再见"),
            ["今天天气很好。", "你好吗？", "「好。」", "再见"]
        );
        assert_eq!(cut_up("a.b\"c d"), ["a.b\"c d"]);
        assert_eq!(cut_up(" \n \n"), Vec::<&str>::new());
    }

    #[test]
    fn paragraphs_are_what_blank_lines_separate() {
        assert_eq!(paragraphs("a\nb\n\n \n\nc\r\n\r\nd"), ["a\nb", "c", "d"]);
        assert!(paragraphs("\n\n").is_empty());
    }

    /// The contract of every packed chunk, over texts that broke the old code.
    #[test]
    fn chunks_stay_under_the_limit_and_lose_nothing() {
        let texts = [
            "One. Two! Three? ".repeat(40),
            "word ".repeat(400),
            "é".repeat(500),
            "今天天气很好。".repeat(80),
            format!("{} Short. End.", "long ".repeat(60)),
            format!("T\n\n{}. a. {}", "x".repeat(150), "mot long ".repeat(30)),
            "line of a log 1.2.3.4\n".repeat(60),
        ];
        for text in &texts {
            for (min, max) in [(1, 1), (1, 7), (10, 60), (50, 50), (60, 200)] {
                let chunks = pack(text, &sentences(text), min, max, |_| false);
                let mut at = 0;
                for c in &chunks {
                    let slice = c.of(text);
                    assert!(slice.chars().count() <= max, "{min}/{max}: {slice:?}");
                    assert_eq!(slice.chars().count(), c.chars());
                    assert_eq!(slice.trim(), slice);
                    assert!(!slice.is_empty());
                    assert!(
                        text[at..c.start].trim().is_empty(),
                        "lost {:?}",
                        &text[at..c.start]
                    );
                    at = c.end;
                }
                assert!(text[at..].trim().is_empty());
            }
        }
    }

    #[test]
    fn a_short_chunk_takes_what_fits_of_the_next_sentence() {
        let text = "Title.\n\nA sentence which is too long to fit beside it.";
        let chunks = pack(text, &sentences(text), 20, 40, |_| false);
        assert_eq!(
            chunks[0].of(text),
            "Title.\n\nA sentence which is too long to"
        );
        assert_eq!(chunks[1].of(text), "fit beside it.");
    }

    #[test]
    fn an_overlap_starts_at_a_word() {
        let text = "alpha beta gamma. delta";
        let delta = sentences(text)[1];
        assert_eq!(with_overlap(text, &delta, 0), "delta");
        assert_eq!(with_overlap(text, &delta, 9), "gamma. delta");
        assert_eq!(with_overlap(text, &delta, 11), "gamma. delta");
        assert_eq!(with_overlap(text, &delta, 99), text);
        let text = "今天天气。很好";
        assert_eq!(with_overlap(text, &sentences(text)[1], 2), "气。很好");
    }
}
