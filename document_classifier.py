import re
from typing import Optional

class DocumentClassifier:
    def __init__(self):
        # Common Turkish invoice keywords
        self.keywords = {
            "e_arsiv": [
                r"e[-\s]?arşiv",
                r"e[-\s]?arsiv",
                r"elektronik arşiv",
                r"elektronik arsiv",
                r"earşiv",
                r"earsiv",
            ],
            "e_fatura": [
                r"e[-\s]?fatura",
                r"efatura",
                r"elektronik fatura",
            ],
            "okc_fisi": [
                r"\bökc\b",
                r"okc",
                r"fiş no",
                r"fis no",
                r"\bfis\b",
                r"z no",
                r"mali değer",
                r"mali deger",
            ],
            "market_fisi": [
                r"toplam",
                r"kdv",
                r"ara toplam",
                r"\bfiş\b",
                r"fis",
            ],
        }

    def normalize(self, text: str) -> str:
        t = text.lower()
        t = t.replace("ş", "s").replace("ç", "c").replace("ö", "o")
        t = t.replace("ğ", "g").replace("ı", "i").replace("ü", "u")
        return t

    def detect_by_keywords(self, t: str) -> Optional[str]:
        """Keyword-based heuristic classification"""
        for doc_type, patterns in self.keywords.items():
            for p in patterns:
                if re.search(p, t):
                    return doc_type
        return None

    def detect_by_invoice_number(self, t: str) -> Optional[str]:
        """Detect structured invoice numbering patterns"""
        # Turkish e-fatura often has invoice numbers like: FAT2024XXXX, EFATXXXXXX, etc.
        if re.search(r"(efat|fat|fnc|einv)[0-9]{4,}", t):
            return "e_fatura"

        # E-Arşiv sometimes uses EA prefix
        if re.search(r"\bea[0-9]{5,}", t):
            return "e_arsiv"

        return None

    def detect_by_layout(self, t: str) -> Optional[str]:
        """Rudimentary layout heuristics (text-only version)"""
        lines = t.splitlines()
        if len(lines) < 4:
            return None

        # Very short lines + time stamps often indicate ÖKC slips
        time_count = sum(1 for line in lines if re.search(r"\b\d{2}:\d{2}:\d{2}\b", line))
        if time_count >= 1 and len(lines) <= 30:
            return "okc_fisi"

        return None

    def classify(self, raw_text: str) -> str:
        """Main classifier"""
        t = self.normalize(raw_text)

        # 1. Keyword detection (most reliable)
        doc_type = self.detect_by_keywords(t)
        if doc_type:
            return doc_type

        # 2. Invoice number patterns
        doc_type = self.detect_by_invoice_number(t)
        if doc_type:
            return doc_type

        # 3. Layout-based detection
        doc_type = self.detect_by_layout(t)
        if doc_type:
            return doc_type

        # Default fallback
        return "unknown"


# Demo use-case
if __name__ == "__main__":
    sample_text = """
    E-ARŞİV FATURA
    Müşteri: Mehmet Yılmaz
    Fatura No: EA123456
    """
    classifier = DocumentClassifier()
    print("Detected type:", classifier.classify(sample_text))
