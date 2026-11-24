"""
backend/preprocessing.py
NLP Preprocessing and Phishing Risk Indicator Extraction.
Retention-first preprocessing preserving URLs, domains, emails, special characters, and punctuation.
"""

import re
from typing import Dict, Any, List

# Suspicious TLDs commonly seen in phishing/spam campaigns
SUSPICIOUS_TLDS = {
    '.xyz', '.top', '.club', '.work', '.biz', '.info', '.click', '.loan',
    '.gq', '.ml', '.cf', '.ga', '.tk', '.men', '.stream', '.date', '.racing'
}

# Known URL shorteners often used to mask malicious destinations
URL_SHORTENERS = {
    'bit.ly', 'tinyurl.com', 't.co', 'goo.gl', 'ow.ly', 'is.gd', 'buff.ly',
    'adf.ly', 'cutt.ly', 'rb.gy', 'shorte.st'
}

# Threat & Urgency indicators
URGENT_PATTERNS = [
    r'\bimmediate(?:ly)?\b',
    r'\burgent(?:ly)?\b',
    r'\bwithin 24 hours\b',
    r'\bwithin \d+ (?:hours|minutes|days)\b',
    r'\baction required\b',
    r'\baccount (?:suspended|terminated|locked|disabled|blocked|restricted)\b',
    r'\bunauthorized (?:access|activity|login)\b',
    r'\bfailure to (?:verify|respond|update|comply)\b',
    r'\bsecurity alert\b',
    r'\blegal action\b',
    r'\bfinal notice\b',
    r'\bwill be closed\b',
    r'\bloss of access\b'
]

# Credential Harvesting indicators
CREDENTIAL_PATTERNS = [
    r'\b(?:enter|verify|confirm|reset|update) (?:your )?(?:password|passcode|pin|credentials)\b',
    r'\b(?:login|sign[ -]?in) (?:here|below|immediately|to verify)\b',
    r'\bsecurity question\b',
    r'\btwo-factor authentication code\b',
    r'\bprovide your (?:ssn|social security|id|credentials)\b',
    r'\bidentity verification\b'
]

# Financial / Wire references
FINANCIAL_PATTERNS = [
    r'\bbank account\b',
    r'\bwire transfer\b',
    r'\bcredit card\b',
    r'\bdebit card\b',
    r'\bbitcoin\b',
    r'\bcrypto(?:currency)?\b',
    r'\btax refund\b',
    r'\binvoice (?:attached|due|overdue|payment)\b',
    r'\bunclaimed funds\b',
    r'\blottery winner\b',
    r'\btransaction fee\b',
    r'\bpayment details\b',
    r'\btransfer (?:funds|money)\b',
    r'\$\s*\d+(?:,\d{3})*(?:\.\d+)?',
    r'\b\d+(?:,\d{3})*(?:\.\d+)?\s*(?:usd|eur|gbp|dollars)\b'
]

# Account Verification patterns
VERIFICATION_PATTERNS = [
    r'\bverify (?:your )?(?:account|identity|email|details|information)\b',
    r'\bconfirm (?:your )?(?:identity|account|details|billing)\b',
    r'\breactivate (?:your )?account\b',
    r'\bvalidate (?:your )?account\b',
    r'\bupdate (?:your )?(?:billing|profile|payment method)\b',
    r'\bsecurity update required\b'
]

# Suspicious Attachment / File Extensions
ATTACHMENT_PATTERNS = [
    r'\.(?:exe|scr|bat|cmd|vbs|js|wsf|iso|dmg|hta|pif|jar)\b',
    r'\b(?:invoice|payment|receipt|document|ticket|statement|scan)\.(?:zip|rar|tar\.gz|7z|html|htm|exe)\b'
]

# Common generic phishing keywords
PHISHING_KEYWORDS = [
    "urgent", "suspend", "suspended", "verify", "verification", "password",
    "credential", "credentials", "authenticate", "compromised", "unauthorized",
    "billing", "refund", "overdue", "wire", "transfer", "lottery", "winner",
    "inheritance", "confidential", "security update", "reactivate", "restore"
]


def clean_email_text(text: str) -> str:
    """
    Retention-first cleaning of email text.
    Preserves URLs, emails, numbers, punctuation, and special symbols
    while normalizing whitespace and casing for uncased BERT tokenization.
    """
    if not isinstance(text, str):
        return ""
    
    # Normalize carriage returns and non-standard spacing
    cleaned = text.replace('\r\n', '\n').replace('\r', '\n')
    # Collapse multiple consecutive whitespace while preserving line structure
    cleaned = re.sub(r'[ \t]+', ' ', cleaned)
    cleaned = re.sub(r'\n{3,}', '\n\n', cleaned)
    # Lowercase for uncased BERT model
    return cleaned.lower().strip()


def extract_risk_indicators(raw_text: str) -> Dict[str, Any]:
    """
    Extracts comprehensive rule-based phishing indicators from raw email text.
    Preserves all indicators and generates human-readable explanations.
    """
    if not isinstance(raw_text, str):
        raw_text = ""

    text_lower = raw_text.lower()

    # 1. URLs extraction and analysis
    url_pattern = r'https?://[^\s<>"]+|www\.[^\s<>"]+'
    urls_found = re.findall(url_pattern, raw_text, flags=re.IGNORECASE)

    suspicious_url_flags = []
    suspicious_domains = []

    # IP address in URL check (e.g. http://192.168.1.1/...)
    ip_url_pattern = r'https?://(?:\d{1,3}\.){3}\d{1,3}'
    if re.search(ip_url_pattern, raw_text):
        suspicious_url_flags.append("IP address used directly in URL hostname")

    # @ in URL check (often used to obscure destination e.g. http://google.com@phishingsite.com)
    at_url_pattern = r'https?://[^\s/@]+@[^\s/]+'
    if re.search(at_url_pattern, raw_text):
        suspicious_url_flags.append("URL contains '@' symbol (userinfo redirection technique)")

    # Analyze individual URLs for shorteners, suspicious TLDs, and excessive subdomains
    for url in urls_found:
        url_l = url.lower()
        # Check shorteners
        for shortener in URL_SHORTENERS:
            if shortener in url_l:
                suspicious_url_flags.append(f"URL Shortener detected: {shortener}")
                suspicious_domains.append(shortener)
                break
        
        # Check suspicious TLDs
        for tld in SUSPICIOUS_TLDS:
            if re.search(re.escape(tld) + r'($|[/?#])', url_l):
                suspicious_url_flags.append(f"Suspicious high-risk TLD detected ({tld})")
                break
        
        # Multiple subdomains check (e.g. secure.login.bank.com.attacker.com)
        domain_match = re.search(r'https?://([^/?#]+)', url_l)
        if domain_match:
            domain = domain_match.group(1)
            parts = domain.split('.')
            if len(parts) >= 4 and not domain.endswith('co.uk') and not domain.endswith('com.au'):
                suspicious_url_flags.append(f"Excessive subdomains in domain: {domain}")
                suspicious_domains.append(domain)

    # 2. Email addresses
    email_pattern = r'[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+'
    emails_found = re.findall(email_pattern, raw_text)

    # 3. Special characters count and frequency
    special_chars = re.findall(r'[@$%!\-?#&*+=^~]', raw_text)
    char_counts = {}
    for c in special_chars:
        char_counts[c] = char_counts.get(c, 0) + 1

    # 4. Urgent or threatening language
    urgent_matches = []
    for pattern in URGENT_PATTERNS:
        found = re.findall(pattern, text_lower)
        if found:
            urgent_matches.extend(found if isinstance(found[0], str) else [m[0] for m in found])

    # 5. Requests for credentials / passwords
    credential_matches = []
    for pattern in CREDENTIAL_PATTERNS:
        found = re.findall(pattern, text_lower)
        if found:
            credential_matches.extend(found if isinstance(found[0], str) else [m[0] for m in found])

    # 6. Financial and bank references
    financial_matches = []
    for pattern in FINANCIAL_PATTERNS:
        found = re.findall(pattern, text_lower)
        if found:
            financial_matches.extend(found if isinstance(found[0], str) else [m[0] for m in found])

    # 7. Account verification requests
    verification_matches = []
    for pattern in VERIFICATION_PATTERNS:
        found = re.findall(pattern, text_lower)
        if found:
            verification_matches.extend(found if isinstance(found[0], str) else [m[0] for m in found])

    # 8. Suspicious attachment / executable file references
    attachment_matches = []
    for pattern in ATTACHMENT_PATTERNS:
        found = re.findall(pattern, text_lower)
        if found:
            attachment_matches.extend(found if isinstance(found[0], str) else [m[0] for m in found])

    # 9. Suspicious keywords list
    keywords_found = [kw for kw in PHISHING_KEYWORDS if re.search(r'\b' + re.escape(kw) + r'\b', text_lower)]

    # Deduplicate lists
    urgent_matches = list(set(urgent_matches))
    credential_matches = list(set(credential_matches))
    financial_matches = list(set(financial_matches))
    verification_matches = list(set(verification_matches))
    attachment_matches = list(set(attachment_matches))
    suspicious_url_flags = list(set(suspicious_url_flags))

    # Generate Human-Readable Explanations / Warning Signs
    warning_signs = []
    if suspicious_url_flags:
        warning_signs.extend(suspicious_url_flags)
    elif len(urls_found) > 0:
        warning_signs.append(f"Contains {len(urls_found)} external URL link(s).")

    if credential_matches:
        warning_signs.append("Explicit request for user passwords or login credentials detected.")

    if urgent_matches:
        warning_signs.append(f"Urgent or threatening language detected: {', '.join(urgent_matches[:3])}.")

    if verification_matches:
        warning_signs.append(f"Unsolicited account verification or reactivation prompt detected.")

    if financial_matches:
        warning_signs.append(f"Financial, banking, invoice, or wire transfer references found.")

    if attachment_matches:
        warning_signs.append(f"Suspicious executable or script attachment reference detected: {', '.join(attachment_matches)}.")

    if len(special_chars) > 25:
        warning_signs.append(f"Unusually high frequency of special characters ({len(special_chars)} symbols).")

    # Heuristic indicator score (for secondary visual telemetry, 0-100)
    heuristic_points = 0
    if len(urls_found) > 0:
        heuristic_points += 15
    if suspicious_url_flags:
        heuristic_points += 25
    if credential_matches:
        heuristic_points += 30
    if urgent_matches:
        heuristic_points += 20
    if verification_matches:
        heuristic_points += 15
    if financial_matches:
        heuristic_points += 15
    if attachment_matches:
        heuristic_points += 25
    if len(keywords_found) >= 3:
        heuristic_points += 10
    heuristic_score = min(100, heuristic_points)

    return {
        "url_count": len(urls_found),
        "urls": urls_found[:10],
        "suspicious_url_flags": suspicious_url_flags,
        "suspicious_domains": suspicious_domains,
        "email_address_count": len(emails_found),
        "email_addresses": emails_found[:10],
        "special_char_count": len(special_chars),
        "special_char_breakdown": char_counts,
        "urgent_language_count": len(urgent_matches),
        "urgent_phrases_found": urgent_matches,
        "credential_request_count": len(credential_matches),
        "credential_phrases_found": credential_matches,
        "financial_reference_count": len(financial_matches),
        "financial_phrases_found": financial_matches[:5],
        "account_verification_count": len(verification_matches),
        "account_verification_phrases_found": verification_matches,
        "suspicious_attachment_references": attachment_matches,
        "suspicious_keywords_found": keywords_found,
        "warning_signs": warning_signs,
        "heuristic_score": heuristic_score
    }
