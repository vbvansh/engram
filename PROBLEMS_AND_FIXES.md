# Problems and Fixes

This page lists the problems found when Engram's memory was tested on the
LoCoMo question set (1,540 answerable questions about 10 long conversations),
and how to fix each one. The numbers come from that test.

## Summary

| # | Problem | How much it costs | Fix in short |
|---|---|---|---|
| 1 | Found memories are thrown away | 149 questions, all answered wrong | Keep found memories when their label does not match — **fixed** (see result below) |
| 2 | False "conflicting evidence" alarms | 95 questions, all answered wrong | Only call it a conflict for facts that can have one value — **fixed** (see result below) |
| 3 | Dates stay as "last week" | Date questions: only 24% correct | Turn relative times into real dates when storing — **fixed** (see result below) |
| 4 | Facts get wrong or vague labels | Feeds problem 1; template answers only 10% correct | Keep searching after a guessed label — **template answers fixed** (see result below); a label list for everyday life, fixed synonyms |
| 5 | Other users' memories crowd out search results | Search missed 8.5% of the right memories; no score change | Filter by user inside the search, not after it — **fixed** (see result below) |
| 6 | Messages are stored without their context | "Does not specify" answers; single-hop 56% correct | Send earlier turns; don't drop a whole message — **fixed** (see result below) |
| 7 | Short answers say "No information available" too often | Normal questions 7 points worse in LoCoMo's official format | Drop the extra "otherwise say no information" rule from the short-answer instruction — **fixed** (see result below) |
| 8 | A stronger answer model breaks Engram's answer format | 138 of 1,986 answers lost with gpt-4.1-mini | Accept near-miss labels; ask again when the final answer is empty — **fixed**; gpt-4.1-mini measured (see result below) |
| 9 | Right answers in the wrong words | 19 of 100 official-F1 points lost on answers judged right | Wording rules for short answers (lists, yes/no, bare dates) — **fixed** (see result below) |
| 10 | Search stops too early | 208 of 453 wrong answers: the right memory was stored but never reached the answer model | Search deeper (30 instead of 12 memories), and also search by keywords — **fixed** (see results below) |
| 11 | The store-or-skip gate throws away real facts | 27% of messages never stored; 45 of 453 wrong answers | Gate instruction for conversations between two people; store again — **proposed** |
| 12 | Found facts have no names | About one fact per question shows an internal id instead of a person or thing | Add the names — **fixed**, no measurable effect (see below) |
| 13 | The answer model does not check whom a fact is about | 18% of trick questions wrong with gpt-6-luna | One sentence in the answer instruction — **fixed** (see result below) |
| 14 | The answer model never sees the original messages | Plain search over the messages beats Engram by 3 points on normal questions | Search the original messages too — **built, off by default, not measured yet** |
| 15 | Some questions are never searched by meaning | 102 of 1,540 questions: 26 right, plain search 79 — the whole gap to plain search | Always add the search by meaning to these question types — **proposed** |

---

## 1. Found memories are thrown away

**What happens.** Some words in a question ("work", "job", "favourite",
"team", "live", "move", "attend", "born", …) make Engram decide in advance
what *label* the answer must have — for example "works at". It then keeps only
facts with exactly that label and throws everything else away, even the right
memory it just found. The reply becomes the fixed sentence *"I don't have
enough verified memory evidence to answer that."*

The expected label can also be invented by the AI planner: for "What is the
name of Lena's cat?" it asked for a "has pet" fact, while the memory said
"Lena owns Biscuit".

**Example.** "When did Melanie go to the pottery **work**shop?" — the word
"work" inside "workshop" makes Engram expect a "works at" fact. The memory
about the workshop is found, then thrown away.

**Cost.** 149 of 1,540 questions (9.7%). All answered wrong.

**Fix.**
- Match keywords as whole words only ("workshop" is not "work").
- Use the expected label to *rank* results, not to *remove* them.
- If no fact has the expected label, give the answer model the memories that
  were found instead of refusing.

**Result — fixed.** Keywords now match whole words, and when no fact has the
expected label after every search route, Engram answers from the memories it
found. Measured on all questions, compared one by one with the run before:

| | Before | After |
|---|---|---|
| Refusals caused by this problem | 194 | 9 |
| The 149 affected questions answered correctly | 0 | 78 |
| Strict score (1,540 questions) | 36.4% | 41.1% (+4.7, not luck) |
| J score (1,540 questions) | 48.5% | 53.3% (+4.7, not luck) |
| Trick (adversarial) questions handled correctly | 68.6% | 66.6% (−2.0, within luck) |
| Correct answers over all 1,986 questions | 867 | 930 (+63) |

All other questions changed only as much as they do by chance, so the gain
comes from the questions this fix targeted. The small drop on trick questions
was expected: some of them were "correct" only because Engram refused
everything.

## 2. False "conflicting evidence" alarms

**What happens.** Before answering, Engram checks whether its facts contradict
each other. It calls it a conflict whenever one person has two different
values for the same kind of fact. But many facts can have several true values
at the same time — a person can be in two teams, have three children, or enjoy
several hobbies. Engram then refuses with *"I found conflicting verified
memory evidence, so I cannot select one current answer."*

Because stored facts have no dates (problem 3), every fact also looks true
"forever", so old and new values always seem to clash.

**Example.** "How does John say his team handles tough opponents?" — John is
a member of more than one team, so Engram sees a "conflict" and refuses.

**Cost.** 95 of 1,540 questions (6.2%). All answered wrong.

**Fix.**
- Only flag a conflict for facts that can have one value at a time (current
  job, home city). Engram's label list already records which facts allow one
  value and which allow many — use it.
- For facts that allow many values, show all of them to the answer model.
- Once facts have dates (problem 3), compare the dates: an old job followed by
  a new job is history, not a conflict.

**Result — fixed.** Engram now calls two facts a conflict only when the
question asks about one kind of fact, that kind can hold just one value at a
time (a current job, a home city), and the found facts of that kind disagree.
A clash in some other fact (Calvin's city) no longer blocks a question about
something else (his goals). Conflicts the database itself marked still stop
the answer. Measured on all questions, compared one by one with the run after
fix 1:

| | Before | After |
|---|---|---|
| Refusals caused by this problem | 111 | 0 |
| The 88 affected questions answered correctly | 1 | 29 |
| Strict score (1,540 questions) | 41.1% | 45.5% (+4.4, not luck) |
| J score (1,540 questions) | 53.2% | 56.8% (+3.6, not luck) |
| Trick (adversarial) questions handled correctly | 66.6% | 66.6% (no change) |
| Correct answers over all 1,986 questions | 930 | 998 (+68) |

The gain has two sources. The affected questions gained 28 and lost none.
Questions that used to search further after a false conflict now answer at
the first step, and gained 28 while losing 10. The remaining questions changed
about as much as they do by chance. The 24 affected trick questions lost 9, as
expected: they were "correct" only because Engram refused all of them.

## 3. Dates stay as "last week"

**What happens.** When a conversation is stored, the date of each message is
not passed to the step that pulls facts out of it. So "I went hiking last
week" is stored with the words "last week" instead of a real date. Each fact
is also stamped with the day it was *stored*, not the day it was *said*.

**Example.** "When did Maria join a gym?" — Engram answers "Maria joined a gym
last week." The correct answer is "the week before 16 June 2023".

**Cost.** Date questions are the weakest group: only 24% correct. It also
causes many of the false conflicts in problem 2.

**Fix.**
- Give the fact-extraction step the date of each message.
- Ask it to turn relative times ("yesterday", "last week", "next month") into
  real dates.
- Store that date with each fact ("true from"), and the message time as
  "said at".
- The conversations must be stored again after this change.

**Result — fixed.** The fact-extraction step now gets the day each message was
said. It keeps the original words and adds the real date: "yesterday
(7 May 2023)", "last week (the week before 9 June 2023)". Each fact is stamped
with the day it was said instead of the day it was stored, and events with a
clear day also get an event date. All conversations were stored again with
this change. Measured on all questions, compared one by one with the run after
fix 4 (same judge); 85 answers lost to dropped connections were asked again.

| | Before | After |
|---|---|---|
| Date answers that only say "last week", "next month"… with no year | 92 | 0 |
| Date questions answered correctly (321) | 104 (32.4%) | 204 (63.6%) |
| Strict score (1,540 questions) | 47.1% | 52.8% (+5.7, not luck) |
| J score (1,540 questions) | 59.4% | 62.1% (+2.7, not luck) |
| Trick (adversarial) questions handled correctly | 62.3% | 57.8% (−4.5, could be luck) |
| Correct answers over all 1,986 questions | 1,003 | 1,071 (+68) |

**Side effect found.** Questions with "recently" or "lately" (68) got worse:
the 45 normal ones went from 31 to 6 correct. Engram measures "recently" from
today's real date, and a fact with an event date but no end date counts as
still true, so an event from 2023 now passes the "recent" filter. Engram then
stops searching early and answers from the wrong facts. **Fixed:** a fact now
counts as recent only if it happened, was said or ended within the recent
period. The 45 normal "recently" questions went from 6 to 35 correct
(measured together with problem 6, see its result).

Storing also failed for 1 message of about 2,900: all messages in a session
now share the session's date, so when a one-value fact changes back and forth
within one session, two records get the same dates and the database refuses
the second. **Fixed** together with problem 6: that one fact is skipped and
the rest of the message is kept.

## 4. Facts get wrong or vague labels

**What happens.** Engram's built-in label list knows only 12 kinds of facts,
mostly about work (works at, manager, role, team). Any other fact keeps
whatever label the AI made up ("inspired by", "busy with",
"has favourite colour"), so similar facts with different labels never match.
Some synonyms are wrong: "attended" always means "attends school", so
"Caroline attended a support group" is stored as *"Caroline attends school:
LGBTQ support group"*.

**Cost.** It feeds problem 1 (labels that never match), and the short template
answers Engram builds from these labels are right only 10% of the time. After
fix 2 more questions reach these templates: 59 template answers, and only 3 of
the 43 on normal questions are right — for example "nate room attended
game_convention and convention." for "When did Nate attend a cooking show?".

**Fix.**
- Add labels for everyday life: likes, hobbies, family, pets, events attended,
  trips, health, plans.
- Fix wrong synonyms ("attended an event" is not "attends school").
- Group similar labels so they count as the same (has favourite colour =
  prefers).

**Result — template answers fixed.** A label guessed from one keyword in the
question ("team", "job", "city") no longer ends the search at the first step.
Engram keeps searching, and the answer model writes the answer from the facts
with that label plus the other memories it found. Questions that ask only for
the label ("Where does Dave live?", "Which team is John on?") keep the fast
lookup. The labels themselves are not changed yet. Measured on all questions,
compared one by one with the run after fix 3. Both runs were graded by the new
judge model (the old one was retired), so these numbers are not comparable with
the tables above. 42 answers lost to dropped connections were asked again.

| | Before | After |
|---|---|---|
| Template answers | 59 | 0 |
| The 176 affected questions answered correctly | 68 | 106 (+38, not luck) |
| Strict score (1,540 questions) | 45.6% | 47.1% (+1.5, could be luck) |
| J score (1,540 questions) | 57.4% | 59.4% (+2.0, borderline) |
| Trick (adversarial) questions handled correctly | 61.7% | 62.3% (no change) |
| Correct answers over all 1,986 questions | 977 | 1,003 (+26) |

The change touches only the 176 questions where the label is guessed; the
other 1,810 questions run the same code as before and changed by chance (−12).
Spread over all 1,540 questions the gain is too small to pass the luck test, so
the fix was kept on the result for the questions it targets, which repeated
in a separate quick check (105 of 176).

## 5. Other users' memories crowd out search results

**What happens.** All users share one search index. A search first picks the
18 memories closest to the question from *everyone*, and only afterwards
removes the ones that belong to other users. If other users have similar
memories, this user may get only a few results — or none.

**Cost.** Affects every question, and a user's results change depending on
how much *other* data is stored. Measured with the 10 conversations stored:
the search found only 91.5% of the 12 memories it should have found, and 5
questions got no results at all. The three conversations with a person called
John crowded each other most.

**Fix.**
- Filter by user *inside* the search, not after it (a search that supports
  filters, or one index per user).
- Until then, fetch many more results before filtering (for example 200
  instead of 18).
- Measure it: count how many of the 18 results belong to the right user.

**Result — fixed.** The search now looks only at the asking user's memories
and ranks all of them exactly, so other users' data can no longer push them
out. Measured on all questions, compared one by one with the run after fix 2:

| | Before | After |
|---|---|---|
| Right memories found by the search (best 12 per question) | 91.5% | 100% |
| Questions that got no search results | 5 | 0 |
| The 128 most-crowded normal questions answered correctly | 54 | 60 (+6, within luck) |
| Strict score (1,540 questions) | 45.5% | 45.5% (no change) |
| J score (1,540 questions) | 56.8% | 57.1% (+0.3, within luck) |
| Trick (adversarial) questions handled correctly | 66.6% | 61.9% (−4.7, just within luck) |
| Correct answers over all 1,986 questions | 998 | 976 (−22, within luck) |
| Time per question (median) | 19 s | 19 s |

The search is now correct, but on this test it did not change the score: the
memories it used to miss were mostly lower-ranked ones. The fix was kept under
a rule agreed before the run: nothing may get significantly worse. Trick
questions came closest. With more of its own memories, Engram more often
answers with details instead of saying it has no record. About half of the
lost trick questions correct the question ("it was Caroline, not Melanie") but
add details, which the strict judge counts as wrong. Watch this in the next
fixes. An internet outage broke part of the first run, so 1,088 questions
were asked again with the same code and the two parts were combined.

## 6. Messages are stored without their context

**What happens.**
- Each pair of messages is read on its own. The earlier part of the
  conversation is not passed along, so "she", "it" or "that place" cannot
  always be worked out.
- If a name could belong to two known people, the whole message is rejected
  and none of its facts are stored.

**Cost.** Not yet measured. It shows up as answers where Engram "did not
know".

**Fix.**
- Send the previous few turns along with each message (the system already
  accepts this).
- When a name is unclear, skip or flag only that one fact and store the rest.

**Result — fixed.** When a message is stored, Engram now looks up the three
message pairs said just before it in the same session and gives them to the
fact-extraction step, which uses them only to work out "she", "it" or "that
trip". For example, "I felt super powerful giving my talk" used to be stored
as "Caroline gave a talk"; now it becomes "Caroline gave a talk at her school
event last week (the week before 9 June 2023)". One fact that cannot be
stored (an unclear name, or two records with the same dates) is now skipped
on its own and the rest of the message is kept. All conversations were stored
again. Measured together with the "recently" fix from problem 3, compared one
by one with the run after fix 5 (same judge):

| | Before | After |
|---|---|---|
| Strict score (1,540 questions) | 52.8% | 59.2% (+6.4, not luck) |
| J score (1,540 questions) | 62.1% | 67.7% (+5.6, not luck) |
| Single-hop questions | 56.4% | 66.0% (+9.6, not luck) |
| "Recently" questions answered correctly (45 normal ones) | 6 | 35 |
| Answers saying the memory "does not specify" | 181 | 132 |
| Trick (adversarial) questions handled correctly | 57.8% | 59.4% (no change) |
| Messages that failed to store | 1 | 0 |
| Correct answers over all 1,986 questions | 1,071 | 1,177 (+106) |

The "recently" fix only changes those 68 questions. On all the others the
normal questions gained 70 (mostly single-hop), which comes from the earlier
turns; storing everything again also adds some randomness. Questions also got
faster (median 22 → 16 seconds).

## 7. Short answers say "No information available" too often

**What happens.** LoCoMo's official test asks for a *short phrase* ("exact
words from the conversation"), gives date questions the hint "use the date of
the conversation", and turns each trick question into a choice between the
trick answer and "Not mentioned in the conversation". Engram got a short-answer
mode for this. Its instruction adds one rule the official test does not have:
*"If the evidence does not answer the question, reply exactly: No information
available."* With that rule, the answer model gives up much more often, even
when it holds the right memories.

**Example.** "How long has John been surfing?" — the long answer said "five
years"; the short answer says "No information available." "Would Caroline
likely have Dr. Seuss books on her bookshelf?" — long answer "Yes, she is
building a library of classic children's books"; short answer "No information
available."

**Cost.** Measured on all 1,986 questions with the same stored memories,
compared one by one with the long answers (22 answers lost to timeouts were
asked again):

| | Long answers | Short answers |
|---|---|---|
| Answer length (median words) | 41 | 3 |
| "No information available" on normal questions | 66 | 329 |
| Strict score (1,540 normal questions) | 59.2% | 52.6% (−6.6, not luck) |
| J score (1,540 normal questions, same judge) | 67.7% | 59.8% (−7.9, not luck) |
| Open-domain questions (96, need a guess like "likely yes") | 44.8% | 13.5% |
| Trick (adversarial) questions handled correctly | 59.4% | 94.6% |
| Correct answers over all 1,986 questions | 1,177 | 1,232 |

Part of the loss is normal for short answers: a long answer can list several
details and include the right one, while a short answer picks one (about 100
questions, e.g. "fresh pastries" instead of "coffee and fresh pastries").
About 64 losses are the extra "no information" rule. The trick questions
became much easier because the two answer options are given.

**Fix.** The extra rule is removed, so the instruction matches the official
test. "No information available." stays only as Engram's fixed answer when its
search finds nothing.

**Result — fixed.** All questions were asked again with the same stored
memories and compared one by one with the short answers before the fix:

| | Before | After |
|---|---|---|
| "No information available" on normal questions | 329 | 7 |
| Open-domain questions (96) | 13.5% | 28.1% (+14.6, not luck) |
| J score, Mem0's own judge gpt-4o-mini (1,540) | 63.3% | 67.1% (+3.8, not luck) |
| J score, our judge (1,540) | 59.8% | 64.2% (+4.4, not luck) |
| Strict score (1,540) | 52.6% | 54.3% (+1.7, could be luck) |
| LoCoMo official F1 (all 1,986) | 54.1 | 55.4 |
| Trick (adversarial) questions, LoCoMo's rule | 94.6% | 94.0% (−0.6, within luck) |
| Correct answers over all 1,986 questions (strict) | 1,232 | 1,254 |

Most questions that used to get "No information available" now get a real
answer, but many of those answers are wrong: the right memory was often not
found in the first place. So the strict score rises only a little, while the
more lenient J score rises clearly. The fix was kept because it makes the
test the same as the official one and nothing got significantly worse.
Eight answers lost to timeouts and a briefly unavailable answer model were
asked again, so every question has a real answer.

**Engram's official LoCoMo result** (all 1,986 questions, LoCoMo's own
question format): **F1 55.4**. J with Mem0's judge gpt-4o-mini on the 1,540
normal questions: **67.1** (single-hop 66.8, multi-hop 66.7, temporal 76.0,
open-domain 40.6). Trick questions: 94.0%. How this compares with other
memory systems: see `STATE_OF_THE_ART.md`.

LongMemEval pilot (6 questions, judge gpt-4o): 4 of 6 right — too few
questions to mean much.

## 8. A stronger answer model breaks Engram's answer format

**What happens.** Engram uses one model to store and search memories and a
second model to write the final answer. To compare fairly with published
systems, the answer model was switched from muse-spark to **gpt-4.1-mini**,
the answer model used in the published comparison tables. Engram asks the
answer model to reply in a fixed form: `{"verdict": "ANSWER", "answer": ...}`.
gpt-4.1-mini broke this form in two ways that muse-spark never did:
- It sometimes wrote the label `"ANSWERABLE"` instead of `"ANSWER"`, copying a
  word from the memory context. The answer itself was fine, but Engram threw
  the whole reply away: *"The answer generator is temporarily unavailable."*
- On the last step, Engram tells the model it *must* answer. gpt-4.1-mini
  still often replied "I need more information" with an empty answer, so
  Engram wrote *"No verified answer was produced."*

**Cost.** 138 of 1,986 answers lost (26 + 112), almost all normal questions.

**Fix.**
- A reply that contains an answer is used, whatever its label says.
- If the final answer comes back empty, Engram asks once more. If it is
  still empty, the short answer is "No information available."

**Result — fixed, and gpt-4.1-mini measured.** The affected questions were
asked again. Same stored memories and same questions; only the answer model
changed (muse-spark → gpt-4.1-mini). Compared one by one:

| | muse-spark | gpt-4.1-mini |
|---|---|---|
| J score, Mem0's own judge gpt-4o-mini (1,540) | 67.1% | 70.1% (+3.0, not luck) |
| Strict score (1,540) | 54.3% | 57.0% (+2.7, not luck) |
| Open-domain questions (strict) | 28.1% | 39.6% (+11.5, not luck) |
| Trick (adversarial) questions, LoCoMo's rule | 93.9% | 94.2% (no change) |
| LoCoMo official F1 (all 1,986) | 55.4 | 54.4 (−0.9, borderline) |
| Correct answers over all 1,986 questions (strict) | 1,254 | 1,309 (+55) |
| Answer length (average words) | 4.5 | 7.5 |

gpt-4.1-mini gets more answers right, but it uses more words ("happy,
focused, motivated, energized, and alive" where the correct answer is
"happy"; "around 2020" for "2020"). LoCoMo's F1 counts word overlap, so the
extra words cost points even when the answer is right: on the 954 questions
both models got right, F1 is 63.7 with muse-spark and 60.8 with gpt-4.1-mini.
The next step, rules for the wording of short answers, targets exactly this.

## 9. Right answers in the wrong words

**What happens.** LoCoMo's official score (F1) counts how many words of the
answer match the expected answer. An answer can be right and still score
low when it is worded differently. With gpt-4.1-mini as the answer model:
- Yes/no questions were answered with a sentence ("Melanie made the black and
  white bowl" where the expected answer is "Yes"): 25 of 39.
- Dates carried relative words or extra words ("last year (2022)" for
  "2022", "around 2020"): 115 of 321 date answers.
- Lists were cut short ("Luna and Oliver" for "Oliver, Luna, Bailey"): 153 of
  249 lists.
- Answers repeated the person's name or added times and reasons ("Jon needed
  to do it for Jon's business" for "for his business"): 254 of 761
  single-hop answers.

**Cost.** Of the 100 possible F1 points, 19 were lost on answers the judge
counted as right.

**Fix.** Four rules for short answers, used only when the question offers no
answer options (trick questions keep their two options):
1. Give only what the question asks for: don't repeat the subject, don't add
   times, places or reasons it does not ask for.
2. When several things are asked, list every one, separated by commas.
3. A yes/no question gets only "Yes" or "No" ("Likely yes" / "Likely no" when
   the memories only suggest it).
4. A date is given as the memories state it ("14 July 2023", "2022"),
   without "last year", "next month" or "around".

**Result — fixed.** Same stored memories, same answer model (gpt-4.1-mini),
only the answer instruction changed; compared one by one:

| | Before | After |
|---|---|---|
| **LoCoMo official F1 (all 1,986)** | 54.4 | **56.1** (+1.7, not luck) |
| F1 on the 1,540 normal questions | 42.9 | 45.4 (+2.5, not luck) |
| F1 on multi-hop questions | 29.9 | 35.6 (+5.7, not luck) |
| J score, Mem0's own judge gpt-4o-mini | 70.1% | 70.6% (no change) |
| Strict score (1,540) | 57.0% | 57.9% (no change) |
| Trick (adversarial) questions, LoCoMo's rule | 94.2% | 93.0% (within luck) |
| Correct answers over all 1,986 (strict) | 1,309 | 1,322 |
| Answer length (average words) | 7.5 | 6.8 |

The judges, who look at meaning, see as many right answers as before; the
answers now use the expected words more often (on the questions both runs got
right, F1 rose from 59.9 to 63.2). The rules cost nothing and bring the
official score to its highest so far.

**Engram's LoCoMo result now** (gpt-4.1-mini answers): official F1 **56.1**,
J (gpt-4o-mini) **70.6** — single-hop 70.9, multi-hop 69.9, temporal 75.4,
open-domain 54.2.

## Where wrong answers lose their memory (analysis, 2026-11-28)

LoCoMo marks the conversation turns that hold each answer. Engram records
which message every stored fact came from, so each of the 453 wrong answers
(normal questions, judged by gpt-4o-mini) was traced: was the fact stored,
did search find it, did it reach the answer model? Search was re-run with a
dummy answer model (nothing stored, no paid calls).

| Where the memory got lost | Wrong answers (453) |
|---|---|
| Never stored: the store-or-skip gate skipped the message (problem 11) | 45 (10%) |
| Stored, but search did not find it (problem 10) | 168 (37%) |
| Found, but dropped when the list was cut to 12 (problem 10) | 40 (9%) |
| Kept, but cut from the answer context by its size limit | 21 (5%) |
| Reached the answer model, answer still wrong | 178 (39%) |
| Stored without any facts | 1 |

For right answers (150 checked), the memory reached the answer model 87% of
the time. Multi-hop questions need several memories: of 138 wrong ones, only
16 got all their pieces to the answer model.

## 10. Search stops too early

**What happens.** Engram's search returns the 12 memories closest in meaning
to the question (setting `retrieval.max_l1_vector_results`) and keeps at
most 12. A conversation has about 320 stored memories. Ranking every memory
of the conversation for the questions where search missed shows that the
right memory is often just below the cut:

| Position of the right memory | Missed by search (168) | Found (239) |
|---|---|---|
| top 12 | 6% | 89% |
| 13–30 | **38%** | 6% |
| 31–50 | 16% | 3% |
| 51–100 | 17% | 2% |
| beyond 100 (different words) | 24% | 1% |

**Cost.** 168 + 40 wrong answers whose memory was stored but never reached
the answer model.

**Fix.** Search deeper: 30 memories instead of 12 (one setting). Memories
beyond position 100 need a different search (by keywords, or a reworded
question) — not done yet.

**Result — fixed.** A quick check first: of 30 questions whose missed memory
ranked 13–30, the memory now reached the answer model in 20 (before: 0).
Then all questions were asked again (same memories, same answer model and
wording rules) and compared one by one:

| | Depth 12 | Depth 30 |
|---|---|---|
| J score, Mem0's own judge gpt-4o-mini (1,540) | 70.6% | **73.0%** (+2.4, not luck) |
| Strict score (1,540) | 57.9% | **60.3%** (+2.5, not luck) |
| **LoCoMo official F1 (all 1,986)** | 56.1 | **57.8** (+1.7, not luck) |
| Multi-hop questions (strict) | 33.3% | 39.7% (+6.4, not luck) |
| Trick questions, LoCoMo's rule | 93.0% | 92.2% (within luck) |
| Correct answers over all 1,986 (strict) | 1,322 | 1,349 |
| Text the answer model reads (median) | 1,300 tokens | 3,000 tokens |

Multi-hop questions gained most: they need several memories, and a bigger
window lets more of them through. The price is about twice the answer-model
cost per question and two seconds more per question. Our strict judge showed
trick questions 2.5 points lower, but 9 of its 19 "losses" were the same
answer as before graded differently; the real change is about 3 questions.

**Engram's LoCoMo result now:** official F1 **57.8**, J (gpt-4o-mini)
**73.0** — single-hop 72.7, multi-hop 73.4, temporal 79.1, open-domain 53.1.

**Second fix: keyword search (30 December 2026).** Some memories are far down
the list by meaning but share a rare word with the question (a name, a title,
a place). Engram now also searches the same facts and messages by words, with
PostgreSQL's full-text search; a word found in few memories counts more. The
two result lists are merged by position (reciprocal rank fusion with its usual
constant, not tuned on this benchmark), and still only 30 results are kept.

A check without any model showed how often the memory holding the answer
reaches the answer model (1,339 questions): 85.8% before, **89.8%** with
keyword search. Then all questions were asked again (DeepSeek stores, gpt-6-luna
answers; both runs include the fix of problem 12):

| | Vector search only | With keyword search |
|---|---|---|
| **LoCoMo official F1 (all 1,986)** | 60.4 | **61.4** (+1.0, not luck) |
| J, judge gpt-6.1-terra (1,540) | 74.0% | **75.8%** (+1.9, not luck) |
| J, judge gpt-4o-mini (1,540) | 75.3% | 76.8% (+1.5, could be luck) |
| Strict (1,540) | 63.0% | **65.4%** (+2.4, not luck) |
| Questions about one fact (J, gpt-6.1-terra) | 76.5% | **79.7%** (+3.2, not luck) |
| Trick questions, LoCoMo's rule | 84.1% | 81.6% (could be luck) |
| Median time per question | 6.5 s | 7.4 s |

The gain comes from where it should: of the 77 questions whose memory keyword
search newly found, 32 were right before and 60 are right now.

## 11. The store-or-skip gate throws away real facts

**What happens.** Before storing a message pair, Engram asks a model whether
it holds anything worth remembering. It skipped 807 of 3,011 LoCoMo pairs
(27%), including real facts: "Yesterday, I took up some community work with
my friends from church" was judged "pure social encouragement"; "I've been
playing my favourite game called Apex Legends" was skipped too. The gate's
instruction is written for a user talking to an AI assistant; LoCoMo is two
people talking, and facts sit in both turns (53 of the skipped answer turns
were in the "assistant" slot, 35 in the "user" slot).

**Cost.** 45 of 453 wrong normal answers (and 24 trick questions) had all
their answer turns skipped.

**A different gate model makes it worse (experiment M3, store of 8 Dec
2026).** With gpt-4.1-mini instead of muse-spark as the storing model, the
gate skipped 1,061 of 3,011 pairs (35%). Of the 1,257 pairs that hold an
answer it skipped 195 (muse-spark: 89), so 128 normal questions lost every
answer turn (muse-spark: 63) — 90 questions lost, 65 of which Engram had
answered right, against 25 gained. Its reasons show the same mistake: "I
bought it a year ago in Paris" (when Jolene bought her snake) and "It's a
mix of drama and romance!" (the genre of Joanna's screenplay) were "casual,
no user-specific information". The pairs it does keep give more facts (4.1
per pair against 3.0). The question run (13 Dec 2026) confirmed the cost: for
the 90 questions it lost, right answers fell from 65 to 32 (see
"Storing-model comparison" below).

**Fix (proposed).** Tell the gate that both turns may come from people and
that any fact in either turn counts; then store all conversations again.

## 12. Found facts have no names

**What happens.** A stored fact only keeps the internal ids of its person and
thing. On the main search path the names were never added back, so the answer
model read `subject: 0652c2dd-...` instead of `Caroline`, and a filter compared
the question's words with that id.

**Cost.** Small. Most of what the answer model reads is the text of whole
messages, which contains the names; only about one fact per question was
affected.

**Result — fixed.** Asked again over all questions, every difference could be
luck (official F1 60.1 → 60.4, J with gpt-6.1-terra 73.4 → 74.0, trick
questions 82.3% → 84.1%). The fix stays because it is correct.

## 13. The answer model does not check whom a fact is about

**What happens.** LoCoMo's trick questions ask about something the *other*
person did ("What does Melanie's necklace symbolize?" when it is Caroline's).
With gpt-6-luna as answer model Engram fell for 18% of them (8% before).

**Fix.** One sentence in the short-answer instruction: check whom each fact is
about; what one person did, has, feels or said is not evidence about another
person. It states only the principle and does not tell the model when to answer
"not mentioned".

**Result — fixed** (30 December 2026, all questions asked again, same memories):

| | Without the rule | With the rule |
|---|---|---|
| **LoCoMo official F1 (all 1,986)** | 61.4 | **63.7** (+2.2, not luck) |
| **Trick questions, LoCoMo's rule** | 81.6% | **92.2%** (+10.5, not luck) |
| J, judge gpt-4o-mini (1,540) | 76.9% | 76.7% (could be luck) |
| J, judge gpt-6.1-terra (1,540) | 76.0% | 75.7% (could be luck) |
| "Not mentioned" on normal questions | 6 | 1 |

Normal questions did not get worse. 63.7 is Engram's best official F1 so far.

## 14. The answer model never sees the original messages

**What happens.** On 1 January 2027 Engram was compared with two simple methods
that use no memory system. The answer model, its instruction and the judges
were the same for all three.

| | Text per question | J, judge gpt-4o-mini (1,540) | J, judge gpt-6.1-terra (1,540) | Official F1 (all 1,986) | Trick questions (LoCoMo rule) |
|---|---|---|---|---|---|
| Whole conversation | 26,500 tokens | **88.1%** | **86.6%** | **67.3** | 68.6% |
| Plain search over the messages | 4,100 tokens | 80.1% | 79.5% | 63.1 | 72.9% |
| Engram (without the rule of problem 13) | 3,900 tokens | 76.9% | 76.0% | 61.4 | **81.6%** |

With the same amount of text, plain search answers more normal questions than
Engram (not luck). Engram is better on date questions (78.8% against 72.6%) and
on trick questions.

**What is missing.** Engram rewrites every message into a short summary and
facts and shows only those. In none of 1,535 questions did the original message
with the answer reach the answer model word for word. Small details get lost on
the way: the nickname "Jo", or "aerial yoga" when another class was also
mentioned. This explains single wrong answers, but not the gap in the table:
that comes from problem 15.

**Fix (built, off by default: `retrieval.message_search`).** Engram also
searches the original messages by meaning and shows the best ones next to the
facts. They take half of the room for evidence (2,100 tokens), so the text does
not get longer. Messages the gate skipped are found too; messages whose memory
was deleted are not. Plain search and Engram fail on different questions: 88.4%
are answered right by at least one of them. That is the upper limit of combining
them, not a forecast. Not measured yet.

## 15. Some questions are never searched by meaning

**What happens.** Engram first decides what kind of question it is. Questions it
takes for an overview, a history or an exact fact go to their own kind of
lookup, and some of them never reach the search by meaning. For overviews the
answer model then often reads only an automatic note such as "This directory
represents an empty branch".

**Cost.** Same comparison as in problem 14 (J, judge gpt-4o-mini):

| | Questions | Plain search right | Engram right |
|---|---|---|---|
| Searched by meaning | 1,438 | 1,155 | 1,158 |
| Never searched by meaning | 102 | 79 | **26** |

With the search by meaning Engram is level with plain search. The whole gap
comes from the other 102 questions. The second judge (gpt-6.1-terra) shows the
same.

**Proposed fix.** Always add the search by meaning to these question types.

## Answer-model comparison (experiments, not fixes)

Same Engram, same stored memories, same search and instructions; only the
model that writes the final answer changes. All runs in LoCoMo's official
format, every question answered (failed answers asked again).

| Answer model | Official F1 (all 1,986) | J, judge gpt-4o-mini (1,540) | Strict (1,540) | Trick questions (LoCoMo rule) |
|---|---|---|---|---|
| gpt-4.1-mini (current) | 57.8 | **73.0** | **60.3%** | 92.2% |
| gpt-4o-mini (M1, 1 Dec 2026) | 52.9 | 64.4 | 51.9% | 83.2% |
| GPT-5, low reasoning effort (M2, 2–7 Dec 2026) | **60.9** | 72.4 | 60.2% | **93.3%** |

gpt-4o-mini is clearly weaker with exactly the same memories (all differences
not luck, every category lower). It answers "no information" or "not
mentioned" to normal questions far more often (320 times against 69), yet it
falls for the trick answer twice as often (73 against 35), and it ignores the
yes/no wording rule. The search was identical, so the difference is in how
well the model reads the memories it is given.

gpt-4o-mini is the answer model (and judge) of the Mem0 paper, so this run
can be placed in that paper's table: Engram 64.4 against Mem0 66.9, Zep (as
run by Mem0) 66.0, LangMem 58.1 and OpenAI's memory 52.9. In this setup the
judge grades answers written by the same model, as in the Mem0 paper.

GPT-5 gets exactly as many questions right as gpt-4.1-mini (J and strict
unchanged; 1,348 against 1,349 correct over all questions), but its answers
are shorter and closer to the expected words, so LoCoMo's official F1 rises
by 3.1 points (not luck; open-domain F1 +12.4). It costs about seven times as
much per answer. Together the two experiments show where Engram's remaining
errors are: a weaker answer model loses about 9 points, a stronger one gains
none — the missing answers are mostly memories that were never found or never
stored, not answers the model got wrong.

## Storing-model comparison (experiment M3, not a fix)

Engram uses a second model to decide which messages to keep (the gate), to
pull facts out of them, and to plan each search. In experiment M3 that model
changed from muse-spark (OpenCode) to gpt-4.1-mini (OpenAI). A different
storing model needs the conversations stored again, so M3 also has a new
store. The answer model stayed gpt-4.1-mini.

| Storing + planning model | Official F1 (all 1,986) | J, judge gpt-4o-mini (1,540) | Strict (1,540) | Trick questions (LoCoMo rule) |
|---|---|---|---|---|
| muse-spark (current) | **57.8** | **73.0** | **60.3%** | **92.2%** |
| gpt-4.1-mini (M3, 13 Dec 2026) | 57.4 | 70.9 | 60.1% | 90.6% |

Overall the two are level: every overall difference could be luck (J −2.1,
p=0.10). Two things are real:

- **The gate threw away more answers.** gpt-4.1-mini skipped 35% of message
  pairs (muse-spark 27%). For the 90 questions whose answer turns only
  gpt-4.1-mini skipped, Engram's right answers fell from 65 to 32; for the 25
  whose answer turns only gpt-4.1-mini kept, they rose from 6 to 21. A
  skipped answer turn costs about half of those answers — the strongest
  evidence so far for fixing the gate (problem 11).
- **Dates got worse** (J for date questions 79.1 → 71.3, not luck). gpt-4.1-mini
  turns "last week" into an exact calendar date when it stores a fact (26.5%
  of its facts carry an exact start date, against 6.7% for muse-spark). The
  answer then says "week starting Monday, 29 May 2023" where LoCoMo expects
  "the week before 9 June 2023", and some of the computed dates are wrong.

gpt-4.1-mini does pull more facts out of each message it keeps (4.1 against
3.0) and plans faster (median question 9 s against 16 s), but storing and
planning would then be paid per call instead of covered by the OpenCode
subscription. muse-spark stays the storing model.

## New baseline with current models (29 December 2026)

muse-spark, the model that stored the conversations and planned the searches,
was retired by its provider, and gpt-4.1-mini, which wrote the answers, shuts
down in January 2027. The conversations were therefore stored again with
current models. The Engram code is the same.

| | Old: muse-spark stores, gpt-4.1-mini answers | New: DeepSeek v4.1 Flash stores, gpt-6-luna answers |
|---|---|---|
| Official F1 (all 1,986) | 57.8 | **60.1** |
| J, judge gpt-4o-mini (1,540) | 73.0 | **74.6** |
| J, judge gpt-6.1-terra (1,540) | 71.3 | **73.4** |
| Strict (1,540) | 60.3% | **63.4%** |
| Trick questions (LoCoMo rule) | **92.2%** | 82.3% |
| Messages skipped by the gate | 27% | 22% |
| Facts per stored message | 3.0 | 4.2 |
| Median time per question | 16 s | 7 s |

The higher official F1 is not luck (p=0.0006); the J gains could still be.
Questions about a single fact improved with every judge. Trick questions got
clearly worse: they ask about something the *other* person did, and the new
answer model almost never says "not mentioned". Two models changed at once, so
this table compares two setups, not two models. New experiments are compared
with the new setup. gpt-6.1-terra is the judge that stays available after
gpt-4o-mini shuts down on 14 January 2027.

On the second benchmark, LongMemEval, the new setup gets 72.9% of a fixed
sample of 70 questions right (official judge gpt-4o; about 10 points of
uncertainty either way). The full 500 questions are still to come.

---

## Order of fixing

1. **Problems 1 and 2 first.** They only change how questions are answered,
   so the stored conversations can be reused — just ask the questions again.
2. **Problems 3 and 6 together.** Both change how conversations are stored,
   so the conversations are stored again once, after both fixes.
3. **Problems 4 and 5.**

Fix one problem at a time and measure each fix on all 1,540 questions,
comparing every question before and after. The answer model is a little
random, so a gain of only 1–2 points can be luck.
