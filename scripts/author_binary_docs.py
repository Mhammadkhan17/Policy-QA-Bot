"""Regenerate the binary corpus documents (annual-leave.docx, infosec.pdf).

The MD corpus lives as plain files; these two exist to exercise the DOCX and
PDF parser paths in seed.py. Run: .venv/bin/python scripts/author_binary_docs.py
"""

from __future__ import annotations

from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "sample_policies"

ANNUAL_LEAVE_SECTIONS: list[tuple[int, str, list[str]]] = [
    (1, "Annual Leave Policy", [
        "Meridian Labs — People Operations. Effective date: January 1, 2023. Version 1. Applies to all employees.",
        "This policy defines paid annual leave at Meridian Labs: how it accrues, how it is requested, how much carries over, and how it interacts with other leave and company holidays.",
    ]),
    (2, "1. Accrual", [
        "Annual leave accrues at twenty days per year for full-time employees, credited at 1.67 days per completed month of service. Part-time employees accrue proportionally to scheduled hours. Accrual begins with the first payroll month, but leave may not be taken during the ninety-day introductory period described in the Onboarding Policy; days accrued during that period remain available afterward.",
        "Employees can see their balance, accrual rate, and pending requests in the HR portal, which is authoritative. Statements sent by managers do not override the portal.",
    ]),
    (2, "2. Requesting leave", [
        "Absences of five consecutive working days or more require a request at least two weeks in advance. Shorter absences require at least three working days of notice where the team schedule allows it. Approval sits with the direct manager, who confirms team coverage before approving. Approved leave appears in the shared team calendar.",
        "The company may cancel or shorten approved leave when a customer or operational commitment requires it, with at least forty-eight hours of notice. Cancelled days remain available for rescheduling in the same quarter without the normal notice period.",
    ]),
    (2, "3. Carryover and expiry", [
        "Up to five unused days carry over into the following calendar year. Days beyond the five-day limit expire at the end of January. Employees approaching the limit receive a reminder from People Operations in November. Expiry never reduces the balance below zero and never creates a negative balance at separation.",
        "There is no cash payment for unused leave during employment. At separation, accrued but unused leave is paid out as required by the law of the employee's jurisdiction.",
    ]),
    (2, "4. Scheduling and quiet periods", [
        "Managers keep at least half of the team available at any time during core project weeks. Between December 15 and January 5 the company quiet period discourages new leave approvals unless coverage is confirmed, and all remaining days for the year should be scheduled before November 30.",
        "First-come, first-served requests win for the same dates once notice requirements are met; seniority does not create priority. Disputes go to the department head, who decides within three working days.",
    ]),
    (2, "5. Relationship to other leave", [
        "Sick leave, parental leave, and statutory leave are recorded separately and never deducted from annual leave. Annual leave is not used during parental leave. If an employee exhausts annual leave and needs unpaid time away, People Operations reviews the request against operational impact, and approval is not guaranteed.",
        "Company holidays are listed separately in the handbook and are paid days off that never count against the annual leave balance. Where a company holiday falls during approved annual leave, the holiday is returned to the employee's balance.",
    ]),
    (2, "6. Questions", [
        "Questions about balances, accrual, or an unusual scheduling situation go to People Operations through the HR portal. Managers may not grant verbal exceptions to the accrual, notice, or carryover rules in this policy; exceptions must be written and approved by People Operations.",
    ]),
]

INFOSEC_SECTIONS: list[tuple[int, str, list[str]]] = [
    (1, "Information Security Policy", [
        "Meridian Labs — IT and Security. Effective date: June 1, 2024. Version 1. Applies to all employees and contractors.",
        "This policy defines how Meridian Labs protects the information entrusted to it: what must be protected, how systems and devices are secured, how suspicious activity is handled, and what happens when the policy is not followed.",
    ]),
    (2, "1. Scope and principles", [
        "The policy covers every system, device, and channel used for Meridian Labs work, including cloud tools approved by IT, personal devices used for work by exception, and paper records. Three principles guide every rule below: least privilege, assume every external message is hostile until verified, and report before you investigate.",
    ]),
    (2, "2. Data classification", [
        "Every piece of information is classified as Public, Internal, or Confidential. Public material is approved for release. Internal covers day-to-day company information such as roadmaps and internal metrics. Confidential covers customer data, personal data of employees, security material such as keys and credentials, and financial results before publication.",
        "Confidential data may be shared only through approved company systems, only with people who need it for their work, and never in personal cloud storage. When in doubt, classify one level higher and ask the security team.",
    ]),
    (2, "3. Accounts and access", [
        "All access goes through single sign-on with multi-factor authentication; no system that holds company data may be accessed with a password alone. Accounts are individual — sharing accounts is prohibited. Access is granted on least privilege and reviewed quarterly by system owners; access that is no longer needed is removed, not left dormant.",
        "Production access is granted by role, logged, and reviewed monthly. Standing administrative access to production systems is limited to a named group and requires justification in the access tool.",
    ]),
    (2, "4. Devices", [
        "Company laptops keep full-disk encryption and the IT management profile enabled at all times; removing either is a policy violation. Operating system and browser updates marked critical must be installed within fourteen days of release. Screens lock automatically after ten minutes of inactivity.",
        "Loss, theft, or suspected compromise of any device is reported to IT within twenty-four hours. IT may remotely wipe a lost device at any time without further approval, as stated in the Equipment Policy.",
    ]),
    (2, "5. Networks and remote work", [
        "On public or guest Wi-Fi, company traffic must go through the VPN; the VPN is also required when handling Confidential data from any untrusted network. Home networks must use WPA2 or WPA3 encryption with a router administrator password that is not the factory default. Company data must not be copied to personal devices or personal cloud accounts.",
    ]),
    (2, "6. Phishing and social engineering", [
        "Unexpected links, attachments, and payment or payroll change requests are treated as suspicious until verified through a known channel — never by replying to the message itself. Every mail client has a report button; reported messages are analyzed by the security team and the reporter is told the outcome.",
        "Employees never install software suggested by an unsolicited caller or chat message. Vendors and candidates requesting access are verified against the contact on file before any account is created.",
    ]),
    (2, "7. Incident reporting", [
        "Any suspected security incident — a clicked link in a suspicious mail, data sent to the wrong recipient, a missing laptop, an unexpected login prompt — is reported to the security team within one hour of discovery, using the incident channel or the emergency number for out-of-hours events.",
        "Report first, preserve evidence (screenshots, mail headers, logs), and do not investigate or remediate alone unless the security team asks you to. Deleting a suspicious mail destroys evidence; leave it in place and report it. The security team owns communication with affected parties.",
    ]),
    (2, "8. Passwords and secrets", [
        "Passwords are stored in the company password manager, are unique per system, and never reused between systems. Credentials and API keys must never appear in source code or configuration committed to a repository; committed secrets are rotated immediately upon discovery, and rotation does not require blame assignment.",
    ]),
    (2, "9. Enforcement", [
        "Violations of this policy are handled under the Code of Conduct, up to and including termination. Accidental violations reported quickly are treated as learning events; concealed violations are treated as serious misconduct. The security team may revoke access immediately while an incident is being investigated, without waiting for the conduct process.",
    ]),
]


def _write_docx(sections: list[tuple[int, str, list[str]]], path: Path) -> None:
    from docx import Document

    doc = Document()
    for level, heading, paragraphs in sections:
        doc.add_heading(heading, level=level)
        for text in paragraphs:
            doc.add_paragraph(text)
    doc.save(path)


def _write_pdf(sections: list[tuple[int, str, list[str]]], path: Path) -> None:
    import pymupdf as fitz

    parts: list[str] = ["<html><body>"]
    for level, heading, paragraphs in sections:
        parts.append(f"<h{level}>{heading}</h{level}>")
        parts.extend(f"<p>{p}</p>" for p in paragraphs)
    parts.append("</body></html>")

    css = (
        "body { font-family: Helvetica; font-size: 11pt; line-height: 1.45; }"
        "h1 { font-size: 20pt; margin-bottom: 6pt; }"
        "h2 { font-size: 14pt; margin-top: 14pt; margin-bottom: 4pt; }"
        "p { margin-bottom: 8pt; }"
    )
    story = fitz.Story(html="".join(parts), user_css=css)
    writer = fitz.DocumentWriter(str(path))
    mediabox = fitz.paper_rect("a4")
    content_rect = mediabox + (56, 56, -56, -56)
    more = True
    while more:
        device = writer.begin_page(mediabox)
        more, _ = story.place(content_rect)
        story.draw(device)
        writer.end_page()
    writer.close()


def main() -> None:
    docx_path = DATA_DIR / "annual-leave.docx"
    pdf_path = DATA_DIR / "infosec.pdf"
    _write_docx(ANNUAL_LEAVE_SECTIONS, docx_path)
    _write_pdf(INFOSEC_SECTIONS, pdf_path)
    for p in (docx_path, pdf_path):
        print(f"wrote {p} ({p.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
