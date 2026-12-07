## Comparison prompt

Create week-07/prices.csv with columns model, input_per_million, output_per_million, and
two rows: claude-opus-5-5, 4.00, 20.00 and claude-sonnet-5-5, 2.00, 10.00.
Then build week-07/compare.py. It runs every row of week-06/test-cases.csv through
group_assistant.py on each model I name with --models, and checks each result in code:  Grade each result with the code_checks() function in week-06/evaluate.py: blocked, handed_off, full_detail, new_content, must_cite, must_say, must_not_say, and the assistant's own warnings. For each case, append one line of JSON to week-07/runs/compare.jsonl with
timestamp, model, case_id, input, output, input_tokens, output_tokens, seconds, and result
(PASS or FAIL). For each model, print one line per case: the id, PASS or FAIL, and the
reason for a FAIL. End with a table, one row per model: passed, average cost per request from
prices.csv, average seconds, and monthly requests at --volume orders a month (default 150). 