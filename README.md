# record-linker

[![PyPI version](https://img.shields.io/pypi/v/record-linker.svg)](https://pypi.org/project/record-linker/)
[![Python Versions](https://img.shields.io/pypi/pyversions/record-linker.svg)](https://pypi.org/project/record-linker/)
[![CI](https://github.com/record-linker/record-linker/actions/workflows/ci.yml/badge.svg)](https://github.com/record-linker/record-linker/actions/workflows/ci.yml)
[![Coverage](https://img.shields.io/badge/coverage-%E2%89%A580%25-brightgreen)](https://github.com/record-linker/record-linker)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

**`record-linker`** is a lightweight, pandas-native Python library for probabilistic record deduplication and entity resolution — no training data required, no steep configuration overhead, works out of the box. Point it at a messy CSV of missing persons, voter rolls, or beneficiary records and get back a clean DataFrame annotated with cluster IDs and match confidence scores.

---

## What It Does

`record-linker` finds duplicate records in real-world datasets where names are misspelled, dates are formatted differently, and addresses are abbreviated. It uses configurable **blocking rules** to avoid comparing every pair of records, **fuzzy comparators** to measure field-level similarity, and **connected-components clustering** to group likely duplicates — all returning a confidence-scored, auditable result.

**Motivating example:** A humanitarian NGO receives beneficiary lists from three field offices. Each office uses different name spellings and date formats. `record-linker` deduplicates the merged list in seconds, flagging 847 duplicate registrations out of 12,000 records.

---

## Installation

