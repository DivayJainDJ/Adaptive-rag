"""Pinned official documents and independently authored evaluation labels."""

import json
from pathlib import Path

RAW = "https://raw.githubusercontent.com/python/cpython/v3.13.0/Doc/library/"
CFR = "https://www.govinfo.gov/content/pkg/CFR-2024-title5-vol1/pdf/"
USC = "https://www.govinfo.gov/content/pkg/USCODE-2023-title5/pdf/"
CENSUS = "https://www2.census.gov/library/publications/2024/demo/"
MANIFEST = {
    "python-csv.txt": ("python", RAW + "csv.rst"),
    "python-json.txt": ("python", RAW + "json.rst"),
    "python-datetime.txt": ("python", RAW + "datetime.rst"),
    "cfr-leave-2024.pdf": ("leave", CFR + "CFR-2024-title5-vol1-part630.pdf"),
    "usc-leave-2023.pdf": ("leave", USC + "USCODE-2023-title5-partIII-subpartE-chap63.pdf"),
    "income-2023.pdf": ("census", CENSUS + "p60-282.pdf"),
    "poverty-2023.pdf": ("census", CENSUS + "p60-283.pdf"),
}
# Q | expected regexes (AND separated by ~, alternative with | only in regex tuples below)
# Source aliases and section/text anchors are separately recorded for citation scoring.
PY_CSV = "python-csv.txt"
PY_JSON = "python-json.txt"
PY_DATE = "python-datetime.txt"
RULE = "cfr-leave-2024.pdf"
LAW = "usc-leave-2023.pdf"
INC = "income-2023.pdf"
POV = "poverty-2023.pdf"

def f(source, anchor, *terms):
    return {"source": source, "anchor": anchor, "terms": list(terms)}

PYTHON = [
 ("direct", "Which newline argument should I use when opening a CSV file for the csv reader?", [f(PY_CSV, "newline=''", r"newline\s*=\s*['\"]{2}")]),
 ("negation", "Does DictReader include the first row as a data record when fieldnames are omitted?", [f(PY_CSV, "omitted from the results", r"omitted|excluded|not included|does not include")]),
 ("paraphrase", "Can the CSV reader infer numeric types for every field by default?", [f(PY_CSV, "automatic data type conversion", r"no automatic|does not automatically|strings")]),
 ("exception", "What happens to unquoted fields with QUOTE_NONNUMERIC when reading CSV?", [f(PY_CSV, "unquoted fields", r"float")]),
 ("direct", "What are the documented values of datetime.MINYEAR and datetime.MAXYEAR?", [f(PY_DATE, "MINYEAR is 1", r"\b1\b"), f(PY_DATE, "MAXYEAR is 9999", r"9999")]),
 ("compare", "Compare what DictReader does with its first row with and without explicit fieldnames.", [f(PY_CSV, "included in the results", r"first row", r"omit|skip|header", r"includ|data record")]),
 ("numerical", "What is the finest resolution for a timedelta?", [f(PY_DATE, "timedelta.resolution", r"one microsecond|1 microsecond|microsecond")]),
 ("direct", "What exception does json raise if the input is not a valid JSON document?", [f(PY_JSON, "JSONDecodeError", r"JSONDecodeError")]),
 ("paraphrase", "How can I keep Unicode characters unescaped in json.dumps?", [f(PY_JSON, "incoming non-ASCII characters escaped", r"ensure_ascii", r"false")]),
 ("exception", "With allow_nan=False, what exception does the encoder raise for an out-of-range floating point value such as NaN?", [f(PY_JSON, "strict compliance", r"ValueError")]),
 ("multi", "For CSV output what should newline be, and for JSON output which option sorts dictionary keys?", [f(PY_CSV, "newline=''", r"newline\s*=\s*['\"]{2}"), f(PY_JSON, "sorted by key", r"sort_keys")]),
 ("reference", "What exception indicates malformed JSON, and which attribute on it gives the line number?", [f(PY_JSON, "JSONDecodeError", r"JSONDecodeError"), f(PY_JSON, "lineno", r"lineno")]),
 ("exception", "What happens to a non-string JSON dictionary key that is not of a supported type when skipkeys is true?", [f(PY_JSON, "skipkeys is true", r"skip|omit|ignor")]),
 ("direct", "What does datetime date.resolution equal?", [f(PY_DATE, "date.resolution", r"one day|1 day|timedelta\(days=1\)")]),
 ("comparison", "Compare the lowest representable year with the maximum representable year for datetime dates.", [f(PY_DATE, "MINYEAR is 1", r"\b1\b"), f(PY_DATE, "MAXYEAR is 9999", r"9999")]),
 ("unanswerable", "What rate limit does the documentation set for the hosted Python CSV API?", []),
 ("partial", "What does ensure_ascii do, and what is the maintainer's direct phone number?", [f(PY_JSON, "incoming non-ASCII characters escaped", r"non.ascii|unicode", r"escap")]),
 ("unanswerable", "Which AWS region stores the temporary files created by the csv module?", []),
]
LEAVE = [
 ("fact", "Under 5 USC 6304, what is the usual annual-leave accumulation limit for employees in the United States?", [f(LAW, "30 days", r"\b30\s+days\b")]),
 ("fact", "Under 5 USC 6304, what is the general accumulation limit for covered employees stationed outside the United States?", [f(LAW, "45 days", r"\b45\s+days\b")]),
 ("fact", "Under 5 USC 6307, how much sick leave accrues per full biweekly pay period?", [f(LAW, "one-half day", r"one.half day|half.day|0\.5 day")]),
 ("negation", "Is there an accumulation limit for sick leave under 5 USC 6307?", [f(LAW, "accumulates for use in succeeding years", r"without limitation|no limit|not limited|succeeding years")]),
 ("temporal", "Under 5 USC 6303, how much annual leave does an employee with less than three years accrue per full biweekly pay period?", [f(LAW, "one-half day", r"one.half day|half.day|0\.5 day")]),
 ("temporal", "Under 5 USC 6303, what is the regular biweekly annual leave accrual for service of 15 years or more?", [f(LAW, "one day for each full biweekly", r"one day|1 day")]),
 ("exception", "Under 5 USC 6303, what is the last full biweekly pay period annual leave accrual for service between 3 and 15 years?", [f(LAW, "one and one-fourth days", r"one and one.fourth|1\.25|one and a quarter")]),
 ("comparison", "Compare the basic domestic and covered overseas annual leave accumulation ceilings under section 6304.", [f(LAW, "30 days", r"\b30\s+days\b"), f(LAW, "45 days", r"\b45\s+days\b")]),
 ("numerical", "Under 5 CFR 630.401, what is the annual sick leave limit for eligible general family care and bereavement for a full-time employee?", [f(RULE, "104 hours", r"104\s+hours")]),
 ("temporal", "Under the paid parental leave regulation, what is the maximum amount of paid parental leave that may substitute for qualifying unpaid FMLA leave?", [f(RULE, "12 weeks", r"12\s+weeks")]),
 ("exception", "Can unused paid parental leave under 5 CFR part 630 be carried beyond the applicable 12-month period?", [f(RULE, "may not be used", r"no|cannot|may not|not available")]),
 ("partial", "What is the domestic annual leave balance cap under section 6304, and what is the OPM hotline number?", [f(LAW, "30 days", r"\b30\s+days\b")]),
 ("comparison", "Contrast the general accumulation treatment of annual leave and sick leave under title 5.", [f(LAW, "30 days", r"\b30\s+days\b"), f(LAW, "accumulates for use in succeeding years", r"without limitation|no limit|succeeding years")]),
 ("multi", "What is the covered overseas cap and the domestic cap on annual leave under 5 USC 6304?", [f(LAW, "45 days", r"\b45\s+days\b"), f(LAW, "30 days", r"\b30\s+days\b")]),
 ("direct", "What main events can qualify for paid parental leave under the regulation?", [f(RULE, "adoption or foster care", r"birth", r"adoption", r"foster care")]),
 ("unanswerable", "What is the current annual leave balance of a named Department of Commerce employee in these documents?", []),
 ("unanswerable", "What is the exact street address of the agency office that signs each employee's parental leave work agreement?", []),
 ("numerical", "What return-to-work commitment is specified for employees after using paid parental leave?", [f(RULE, "12 weeks of work", r"12\s+weeks")]),
]
CENSUS_DOCS = [
 ("fact", "What was real median household income in the United States in 2023?", [f(INC, "$80,610", r"80,?610")]),
 ("fact", "What was the 2023 official poverty rate?", [f(POV, "11.1", r"11\.1\s*(?:%|percent)")]),
 ("numerical", "How many people were in poverty in 2023 under the official measure?", [f(POV, "36.8 million", r"36\.8\s+million")]),
 ("comparison", "What was the real median household income estimate for 2022 as reported alongside the 2023 estimate?", [f(INC, "$77,540", r"77,?540")]),
 ("comparison", "By how much did real median household income increase in 2023 relative to 2022?", [f(INC, "4.0 percent", r"4(?:\.0)?\s*(?:%|percent)")]),
 ("reference", "What was the 2023 official poverty rate, and how far did that rate fall compared with 2022?", [f(POV, "fell 0.4 percentage points", r"11\.1", r"0\.4\s+percentage\s+points")]),
 ("multi", "Give both the 2023 median household income and the official poverty rate for the same year.", [f(INC, "$80,610", r"80,?610"), f(POV, "11.1", r"11\.1\s*(?:%|percent)")]),
 ("comparison", "What was the 2023 Supplemental Poverty Measure rate, as opposed to the official poverty rate?", [f(POV, "12.9 percent", r"12\.9\s*(?:%|percent)")]),
 ("numeric", "What was the 2023 weighted average poverty threshold for a family of four?", [f(POV, "30,900", r"30,?900")]),
 ("multi", "Name the survey supplement used by the income and poverty reports.", [f(INC, "Current Population Survey", r"current population survey|CPS", r"annual social and economic supplement|ASEC")]),
 ("negation", "Was the 2023 official number of people in poverty statistically different from the 2022 number?", [f(POV, "not statistically different", r"not statistically different|no significant|not significant")]),
 ("table", "What was the 2023 median income estimate for family households in Table A-1?", [f(INC, "102,800", r"102,?800")]),
 ("table", "What was the 2023 real mean household income for all households in Table A-3?", [f(INC, "114,500", r"114,?500")]),
 ("partial", "What was the 2023 official poverty rate and what is the 2035 official poverty rate?", [f(POV, "11.1", r"11\.1\s*(?:%|percent)")]),
 ("temporal", "Which two calendar years are compared for the report's headline real median household income change?", [f(INC, "2022 estimate", r"2022", r"2023")]),
 ("unanswerable", "Which named household in the survey had exactly the 2023 median household income?", []),
 ("unanswerable", "What is the published final poverty rate for 2050 in these reports?", []),
 ("comparison", "Compare the official and Supplemental Poverty Measure rates for 2023.", [f(POV, "11.1", r"11\.1"), f(POV, "12.9", r"12\.9")]),
]

def cases():
    result = []
    for collection, items in (("python", PYTHON), ("leave", LEAVE), ("census", CENSUS_DOCS)):
        for number, (kind, query, facts) in enumerate(items, 1):
            result.append({"id": f"{collection}-{number:02}", "collection": collection, "kind": kind,
                           "split": "dev" if number <= 4 else "heldout",
                           "question": query, "facts": facts, "representative": number in {5, 7, 11, 16}})
    return result

if __name__ == "__main__":
    Path(__file__).with_name("realworld_labels.json").write_text(json.dumps(cases(), indent=2) + "\n")
