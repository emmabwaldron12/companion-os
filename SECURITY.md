# Security Policy

## Supported Versions

| Version | Supported          |
| ------- | ------------------ |
| latest  | :white_check_mark: |

## Reporting a Vulnerability

We take security seriously at CompanionOS. If you discover a security vulnerability, please report it responsibly.

### How to Report

1. **Do NOT open a public GitHub issue** for security vulnerabilities.
2. Email your report to **security@companionos.dev** (replace with your actual contact).
3. Include as much detail as possible:
   - Description of the vulnerability
   - Steps to reproduce
   - Potential impact
   - Suggested fix (if any)

### What to Expect

- **Acknowledgment** within 48 hours of your report.
- **Status update** within 5 business days with our assessment.
- **Resolution timeline** communicated once the issue is confirmed.
- **Credit** in our security acknowledgments (unless you prefer anonymity).

### Scope

The following are in scope:

- Prompt injection and LLM manipulation vulnerabilities
- Authentication and authorization bypasses
- Data exposure (persistent memory, user PII)
- API security issues (rate limiting bypasses, key exposure)
- Cross-site scripting (XSS) and injection attacks
- Server-side request forgery (SSRF)
- Insecure data storage or transmission

### Out of Scope

- Denial of service (DoS) attacks
- Social engineering
- Issues in third-party dependencies (report upstream, but let us know)
- Issues requiring physical access to a user's device

### Safe Harbor

We will not pursue legal action against researchers who:

- Act in good faith and follow this policy
- Avoid accessing or modifying other users' data
- Do not degrade service availability
- Report findings promptly and allow reasonable time for remediation
