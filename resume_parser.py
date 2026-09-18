"""
resume_parser.py

Extracts structured fields from raw resume text: contact info, named
entities (person, organizations), and section content (skills,
experience, education, projects, certifications), via spaCy NER,
regex, and fuzzy header matching.
"""

import re
import spacy
import phonenumbers
from rapidfuzz import fuzz

nlp = spacy.load("en_core_web_sm")


class ResumeParser:
    def __init__(self):
        self.section_headers = {
            "skills": [
                "skills", "technical skills", "technical expertise",
                "expertise", "competencies", "core competencies", "tech stack",
            ],
            "experience": [
                "experience", "professional experience", "work experience",
                "employment", "career history",
            ],
            "education": [
                "education", "academic background", "academic qualifications",
                "qualification",
            ],
            "projects": ["projects", "academic projects", "personal projects"],
            "certifications": ["certifications", "certificates", "licenses"],
        }

    def extract_email(self, text):
        match = re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", text)
        return match.group(0) if match else ""

    def extract_job_role(self, experience_lines):
        """Heuristic: the first line of the experience section is very often
        a job title, e.g. 'Senior Software Engineer — Acme Corp (2021-2023)'."""
        if not experience_lines:
            return ""

        first_line = experience_lines[0].strip()
        if not first_line:
            return ""

        # Job titles are short; a long first line is more likely a paragraph
        # of prose than an actual title, so skip it rather than guess wrong.
        if len(first_line.split()) > 8:
            return ""

        # Strip anything after a separator that usually introduces the
        # company/dates part of the line.
        for separator in [" — ", " – ", " - ", " at ", " | ", ","]:
            if separator in first_line:
                first_line = first_line.split(separator)[0]
                break

        return first_line.strip()

    def extract_phone(self, text):
        try:
            for match in phonenumbers.PhoneNumberMatcher(text, None):
                return phonenumbers.format_number(
                    match.number, phonenumbers.PhoneNumberFormat.INTERNATIONAL
                )
        except:
            pass
        return ""

    def extract_name(self, doc):
        for ent in doc.ents:
            if ent.label_ == "PERSON":
                return ent.text
        return ""

    def extract_organizations(self, doc):
        orgs = []
        for ent in doc.ents:
            if ent.label_ == "ORG":
                orgs.append(ent.text)
        return list(dict.fromkeys(orgs))

    def match_header(self, line):
        line = line.lower().strip()

        # Real section headers are short lines, not full sentences -- this
        # guards against a header phrase coincidentally appearing inside a
        # long paragraph.
        if len(line.split()) > 6:
            return None

        for section, headers in self.section_headers.items():
            for header in headers:
                # partial_ratio finds the header as a near-match *within*
                # the line, so "Technical Skills:" or "SKILLS & TOOLS" still
                # match "skills" -- fuzz.ratio alone requires the whole line
                # to closely equal just the header word, which fails the
                # moment a resume adds a colon or extra words.
                if fuzz.partial_ratio(line, header) > 90:
                    return section
        return None

    def detect_sections(self, text):
        sections = {
            "skills": [], "experience": [], "education": [],
            "projects": [], "certifications": [], "other": [],
        }
        current = "other"

        for line in text.splitlines():
            line = line.strip()
            if line == "":
                continue
            header = self.match_header(line)
            if header:
                current = header
                continue
            sections[current].append(line)

        return sections

    def parse(self, text):
        doc = nlp(text)
        sections = self.detect_sections(text)

        return {
            "name": self.extract_name(doc),
            "email": self.extract_email(text),
            "phone": self.extract_phone(text),
            "organizations": self.extract_organizations(doc),
            "skills": "\n".join(sections["skills"]),
            "experience": "\n".join(sections["experience"]),
            "job_role": self.extract_job_role(sections["experience"]),
            "education": "\n".join(sections["education"]),
            "projects": "\n".join(sections["projects"]),
            "certifications": "\n".join(sections["certifications"]),
            "raw_text": text,
        }


parser = ResumeParser()


def parse_resume(text):
    return parser.parse(text)