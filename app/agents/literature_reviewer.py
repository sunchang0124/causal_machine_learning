"""Literature Reviewer Agent: Searches PubMed for related causal studies."""

import xml.etree.ElementTree as ET
import urllib.parse
import json
from app.utils.llm import call_llm

SYSTEM_PROMPT = """You are a medical literature review specialist for causal inference studies.

Given search results from PubMed, you:
1. Summarize the most relevant prior studies
2. Compare their findings to the current analysis
3. Identify gaps in the literature that this study addresses
4. Note methodological approaches used in prior work
5. Highlight any consensus or conflicting evidence

Focus on:
- Causal methodology used (RCT, observational with propensity matching, etc.)
- Sample sizes and populations
- Effect sizes and their clinical significance
- Limitations acknowledged by prior studies

Respond in well-structured markdown with a summary table of key studies."""


def search_pubmed(query: str, max_results: int = 10) -> list:
    """Search PubMed and return article summaries."""
    import urllib.request

    # Search for IDs
    encoded_query = urllib.parse.quote(query)
    search_url = (
        f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
        f"?db=pubmed&term={encoded_query}&retmax={max_results}&retmode=json"
    )

    try:
        with urllib.request.urlopen(search_url, timeout=10) as resp:
            search_data = json.loads(resp.read().decode())
        ids = search_data.get("esearchresult", {}).get("idlist", [])

        if not ids:
            return []

        # Fetch summaries
        id_str = ",".join(ids)
        fetch_url = (
            f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
            f"?db=pubmed&id={id_str}&retmode=json"
        )

        with urllib.request.urlopen(fetch_url, timeout=10) as resp:
            fetch_data = json.loads(resp.read().decode())

        articles = []
        for pmid in ids:
            article = fetch_data.get("result", {}).get(pmid, {})
            if article:
                articles.append({
                    "pmid": pmid,
                    "title": article.get("title", "N/A"),
                    "authors": ", ".join(
                        a.get("name", "") for a in article.get("authors", [])[:3]
                    ),
                    "journal": article.get("fulljournalname", "N/A"),
                    "pubdate": article.get("pubdate", "N/A"),
                })
        return articles

    except Exception as e:
        return [{"error": str(e)}]


class LiteratureReviewerAgent:
    """Agent that reviews relevant literature from PubMed."""

    def review(self, treatment_name: str, control_name: str,
               outcome_name: str, study_findings: str = "") -> str:
        """Search PubMed and provide a literature review."""

        # Build search queries
        queries = [
            f"{treatment_name} {outcome_name} causal",
            f"{treatment_name} vs {control_name} cardiovascular",
            f"TKI cardiotoxicity causal inference",
        ]

        all_articles = []
        for q in queries:
            articles = search_pubmed(q, max_results=5)
            all_articles.extend(articles)

        # Deduplicate by PMID
        seen = set()
        unique_articles = []
        for a in all_articles:
            pmid = a.get("pmid")
            if pmid and pmid not in seen:
                seen.add(pmid)
                unique_articles.append(a)

        articles_text = json.dumps(unique_articles[:15], indent=2)

        prompt = f"""Review the literature relevant to this causal study:

**Study**: Effect of {treatment_name} vs {control_name} on {outcome_name}

**Current study findings**: {study_findings if study_findings else 'Not yet available'}

**PubMed search results**:
{articles_text}

Please provide:
1. Summary of the most relevant prior studies (what did they find?)
2. How does existing evidence compare to our analysis?
3. What causal methods have been used in prior work?
4. Gaps in the literature this study could address
5. Key references to cite

If no relevant articles were found, discuss what is generally known about
TKI cardiotoxicity from clinical guidelines and known drug side effect profiles."""

        return call_llm(SYSTEM_PROMPT, prompt)
