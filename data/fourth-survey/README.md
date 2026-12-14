# Survey four · frozen evaluation set

Version 1 was frozen in Git commit `62fd610ead26cdc8aed35b154499b239d5822cd2` on December 14, 2026, before any model run. It contains 120 synthetic English questions in shuffled order, with IDs W001–W120. The AI assistant authored the questions and the provisional labels. No independent reviewer has validated the key.

## Files

- [Blind review CSV](blind-review.csv) contains the ID, original question, answer scale and an empty `reference_group` column. Give independent reviewers a copy of this file alone. Save their judgments separately.
- [Freeze manifest](frozen.json) records the input version, category counts and SHA-256 checksums. Its `baseline` field points to the code immediately before the freeze.
- [Reference key](author-key.csv) contains one label per ID. Keep it separate from model inputs and blind review.

## Label boundaries

Each intent has 20 questions. Label the measurement the respondent is asked about, even when the wording mentions several events.

| Intent | Measurement |
| --- | --- |
| Arrival by promised date | Arrival relative to a stated date, schedule or promised window |
| Elapsed delivery time | Duration from ordering to delivery, including a fixed interval without a promise |
| Package condition | Physical state of the outer packaging on arrival |
| Refund approval | The merchant’s decision to grant or decline reimbursement |
| Refund received | Whether the customer actually got the funds back |
| Refund processing time | Duration from authorization or issuance to the funds becoming available |

There are 7,140 unordered pairs. The reference partition contains 1,140 same-intent and 6,000 different-intent pairs. These counts come directly from the reference labels.

## Using the freeze

Develop settings, prompts, definitions and hard negatives on the earlier surveys and existing seed pool. Lock the configurations before using this survey. Every applicable method should receive the same 120 question texts. Keep IDs for joining, and reserve answer scales for human review. Save predictions before joining the key by ID to score them.

Run the data-only integrity checks from the repository root with `python -m unittest tests.test_fourth_survey -v`. They use the Python standard library. If review reveals a labeling issue, document it separately and version any corrected key so the original comparison remains reproducible.
