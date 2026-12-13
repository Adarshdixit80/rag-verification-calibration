"""Curated research verification examples spanning all requested hallucination categories."""

from __future__ import annotations

from typing import Dict, List

RESEARCH_EXAMPLES: List[Dict[str, str]] = [
    {
        "id": "supported_bb_king",
        "category": "Supported Summary",
        "title": "B.B. King Hospitalization (Faithful)",
        "source_label": "Supported (RAGTruth-style example)",
        "evidence": (
            "Blues legend B.B. King was hospitalized for dehydration, though the ailment didn't keep him out for long. "
            "King's dehydration was caused by his Type II diabetes, but he is much better, his daughter Claudette King "
            "told the Los Angeles Times. The legendary guitarist and vocalist released a statement thanking fans for their "
            "well wishes and reassuring them that he was resting comfortably at home."
        ),
        "summary": (
            "Blues legend B.B. King was briefly hospitalized for dehydration caused by his Type II diabetes. "
            "According to his daughter Claudette King, he is much better and has thanked fans while resting at home."
        ),
    },
    {
        "id": "incorrect_date",
        "category": "Incorrect Date",
        "title": "Space Invaders Development Year Error",
        "source_label": "Hallucinated (Date Mismatch)",
        "evidence": (
            "The classic video game Space Invaders was developed in Japan back in the late 1970s. "
            "In 2015, Japan's Defense Minister Gen Nakatani revealed that the country's Air Self Defense Force "
            "had never detected any extraterrestrial objects during airspace monitoring patrols."
        ),
        "summary": (
            "Space Invaders was originally released in Japan in 1998. "
            "In 2019, Japan's Defense Minister stated that the Air Self Defense Force had never detected extraterrestrial objects."
        ),
    },
    {
        "id": "incorrect_number",
        "category": "Incorrect Numerical Value",
        "title": "Migration Statistics Distortion",
        "source_label": "Hallucinated (Numerical Error)",
        "evidence": (
            "They come from more than 20 countries, drawn to Libya as the funnel to Europe. "
            "In 2014 more than 80% of them headed for the Libyan coast as the easiest point of embarkation. "
            "Along the way they must cross deserts and mountains, risking kidnap or robbery."
        ),
        "summary": (
            "Migrants from 50 countries traveled through Libya toward Europe in 2014, with only 15% heading for the Libyan coast. "
            "Many face severe hazards including desert crossings and kidnapping along the route."
        ),
    },
    {
        "id": "incorrect_entity",
        "category": "Incorrect Entity Name",
        "title": "Broadcast Network Substitution",
        "source_label": "Hallucinated (Entity Swap)",
        "evidence": (
            "Nikolaj Coster-Waldau is a Danish actor who worked with the Fox Broadcasting Company. "
            "He then landed a breakthrough role in a Danish thriller film released in 1994."
        ),
        "summary": (
            "Nikolaj Coster-Waldau is a Swedish actor who signed an exclusive deal with Warner Bros. Pictures "
            "before starring in a thriller released in 1994."
        ),
    },
    {
        "id": "missing_evidence",
        "category": "Missing Evidence",
        "title": "Incomplete Context for Citizenship Claim",
        "source_label": "Uncertain / Unsupported (Missing Key Sentence)",
        "evidence": (
            "Historical archives continue to preserve legal testimonies regarding territorial status. "
            "A federal court decision regarding voting rights could arrive any day."
        ),
        "summary": (
            "Emy Afalava, a decorated veteran born in American Samoa in 1900, has been denied the right to vote "
            "under the federal government's interpretation of the Fourteenth Amendment."
        ),
    },
    {
        "id": "contradictory_info",
        "category": "Contradictory Information",
        "title": "Flight Investigation Statement Inversion",
        "source_label": "Hallucinated (Direct Contradiction)",
        "evidence": (
            "Marseille prosecutor Brice Robin insisted Wednesday that he was not aware of any video footage from on board "
            "the crashed aircraft. He told reporters that so far no videos were used in the crash investigation."
        ),
        "summary": (
            "Marseille prosecutor Brice Robin confirmed Wednesday that investigators had obtained and reviewed onboard "
            "cell phone video footage as the primary evidence in the crash investigation."
        ),
    },
    {
        "id": "irrelevant_evidence",
        "category": "Irrelevant Evidence",
        "title": "Cross-Domain Distractor Context",
        "source_label": "Unsupported (Irrelevant Retrieval)",
        "evidence": (
            "Photosynthesis in marine phytoplankton accounts for approximately half of Earth's oxygen production. "
            "The Kuiper Belt extends from the orbit of Neptune to approximately fifty astronomical units from the Sun. "
            "Gothic cathedrals often employ ribbed vaults and flying buttresses to distribute structural loads."
        ),
        "summary": (
            "New Belgium Brewery and Ben & Jerry's collaborated on a salted caramel brownie beer "
            "to raise awareness for environmental policy initiatives."
        ),
    },
]
