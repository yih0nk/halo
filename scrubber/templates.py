"""Hand-written document fragments with detail slots, one disjoint set per split, and the harder ones of level 3."""

KINDS = ("email", "medical_note", "contract_clause", "support_chat", "hr_note")

# A slot is {TYPE_N} or {PERSON_N.first} / {PERSON_N.last}. EMAIL_N belongs to PERSON_N when the document has one.
FRAGMENTS: dict[str, dict[str, dict[str, tuple[str, ...]]]] = {
    "train": {
        "email": {
            "open": (
                "Subject: Updated contact details for {PERSON_1}\n\nHi {PERSON_2.first},",
                "Subject: Following up on our call\n\nDear {PERSON_2},",
            ),
            "body": (
                "I wanted to confirm that {PERSON_1} has moved to {ADDRESS_1}. Please update the file and send any "
                "paperwork there from now on.",
                "You can reach {PERSON_1.first} directly at {PHONE_1} or {EMAIL_1}. {PERSON_1.first} prefers a call "
                "before noon.",
                "The refund should go to account {ACCOUNT_1}, the same one {ORG_1} has used for payroll since last "
                "spring.",
            ),
            "indirect": (
                "A word of caution before you write back: {PERSON_1.first} is {INDIRECT_1}, so please keep the "
                "details to yourself.",
                "You may already know who I mean, since {PERSON_1.last} is {INDIRECT_1}.",
            ),
            "close": (
                "Thanks for sorting this out.\n\nBest,\n{PERSON_3.first}",
                "Let me know if anything is missing.\n\nRegards,\n{PERSON_3}\n{ORG_1}",
            ),
        },
        "medical_note": {
            "open": (
                "Clinic note. Patient: {PERSON_1}. Date of birth: {DATE_1}. Record number: {ID_1}.",
                "Progress note for {PERSON_1} (DOB {DATE_1}), seen at {ORG_1}.",
            ),
            "body": (
                "{PERSON_1.first} reports three weeks of intermittent chest tightness on exertion, with no pain at "
                "rest. Blood pressure was 138 over 86 and the resting ECG was unremarkable.",
                "The patient lives alone at {ADDRESS_1} and works shifts at {ORG_2}, which makes regular meals "
                "difficult. We discussed a simpler dosing schedule.",
                "Referred by Dr. {PERSON_2.last}. Results should be phoned to the patient on {PHONE_1}; a voicemail "
                "may be left.",
            ),
            "indirect": (
                "Social history: the patient is {INDIRECT_1}, and is worried that colleagues will learn of the "
                "diagnosis.",
                "Of note, {PERSON_1.last} is {INDIRECT_1}, so discretion at the front desk matters.",
            ),
            "close": (
                "Plan: repeat bloods in two weeks and review. Signed, Dr. {PERSON_2}.",
                "Follow-up booked in {PLACE_1} next month. Dictated by Dr. {PERSON_2.last}.",
            ),
        },
        "contract_clause": {
            "open": (
                'This Services Agreement is made between {ORG_1} (the "Company") and {PERSON_1} (the "Contractor"), '
                "residing at {ADDRESS_1}.",
                "Clause 1. Parties. {ORG_1}, with offices in {PLACE_1}, engages {PERSON_1} as an independent "
                "consultant under the terms below.",
            ),
            "body": (
                "Fees shall be paid monthly by transfer to account number {ACCOUNT_1}, within thirty days of a valid "
                "invoice.",
                "Notices to the Contractor shall be sent to {EMAIL_1}, and are deemed received on the next business "
                "day.",
                "The Contractor's tax identification number is {ID_1}. The Contractor is responsible for all taxes "
                "arising from the fees.",
            ),
            "indirect": (
                "The parties acknowledge that the Contractor is {INDIRECT_1}, and that publicity about this "
                "engagement is to be avoided.",
                "For the avoidance of doubt, the Contractor, being {INDIRECT_1}, shall not be named in any press "
                "release.",
            ),
            "close": (
                "Signed on behalf of the Company by {PERSON_2}, and by the Contractor, {PERSON_1}.",
                "This agreement is governed by the laws applicable in {PLACE_1}. Signed: {PERSON_1}.",
            ),
        },
        "support_chat": {
            "open": (
                "Agent: Thanks for contacting {ORG_1} support. Who am I speaking with?\nCustomer: This is {PERSON_1}.",
                "Customer: Hi, my name is {PERSON_1} and I have a problem with my last bill.\n"
                "Agent: Sorry to hear that, {PERSON_1.first}. Let me take a look.",
            ),
            "body": (
                "Agent: Can you confirm the email on the account?\nCustomer: Sure, it's {EMAIL_1}.\n"
                "Agent: Thank you, I found it.",
                "Customer: The charge came out of account {ACCOUNT_1} twice.\n"
                "Agent: I can see both payments. I will reverse the second one today.",
                "Agent: Is {PHONE_1} still the best number for you?\n"
                "Customer: Yes, and the delivery address is {ADDRESS_1}.",
            ),
            "indirect": (
                "Customer: Please be careful with this, I'm {INDIRECT_1} and people talk.\n"
                "Agent: Understood, your details stay with us.",
                "Customer: Everyone here knows me as {INDIRECT_1}, so I'd rather this stayed private.\n"
                "Agent: Of course.",
            ),
            "close": (
                "Agent: All done, {PERSON_1.first}. Is there anything else?\nCustomer: No, thanks.",
                "Agent: You'll get a confirmation shortly. Have a good day, {PERSON_1.first}.\nCustomer: You too.",
            ),
        },
        "hr_note": {
            "open": (
                "HR file note regarding {PERSON_1}, employee ID {ID_1}, {ORG_1}.",
                "Confidential memo. Subject: {PERSON_1} (born {DATE_1}), currently with the {PLACE_1} office of "
                "{ORG_1}.",
            ),
            "body": (
                "{PERSON_1.first} raised a complaint about scheduling with line manager {PERSON_2} on Tuesday. Both "
                "agreed to a mediated meeting next week.",
                "Salary will be paid into account {ACCOUNT_1} from the next cycle. The home address on file is "
                "{ADDRESS_1}.",
                "Emergency contact: {PERSON_3}, reachable on {PHONE_1}. Personal email on file: {EMAIL_1}.",
            ),
            "indirect": (
                "Background: outside work, {PERSON_1.first} is {INDIRECT_1}, which is why the case drew attention.",
                "Note that the employee is {INDIRECT_1}; managers should not discuss the matter in public.",
            ),
            "close": (
                "Next review in thirty days. Prepared by {PERSON_4}, People Operations.",
                "Filed by {PERSON_4}. No further action for now.",
            ),
        },
    },
    "eval": {
        "email": {
            "open": (
                "To: {EMAIL_2}\nSubject: Member query\n\nHello {PERSON_2.first},\n\nI'm writing about {PERSON_1}.",
                "Subject: Introduction\n\n{PERSON_2.first}, meet {PERSON_1}, who I mentioned last week.",
            ),
            "body": (
                "Our records show {PERSON_1.first}'s date of birth as {DATE_1} and the membership number as {ID_1}. "
                "Tell me if either is wrong.",
                "{PERSON_1.first} recently left {ORG_1} and is now based in {PLACE_1}. The quickest way to get in "
                "touch is {PHONE_1}.",
            ),
            "indirect": (
                "I should add that {PERSON_1.first} is {INDIRECT_1}, which makes this a delicate matter.",
                "Since {PERSON_1.last} is {INDIRECT_1}, I'd keep this thread small.",
            ),
            "close": (
                "Warm regards,\n{PERSON_3}",
                "Speak soon,\n{PERSON_3.first}\n{ORG_2}",
            ),
        },
        "medical_note": {
            "open": (
                "Discharge summary\nName: {PERSON_1}\nBorn: {DATE_1}\nHospital number: {ID_1}",
                "Referral letter concerning {PERSON_1}, of {ADDRESS_1}.",
            ),
            "body": (
                "Admitted through the emergency department after a fall at home. X-ray showed a wrist fracture, "
                "which was set under local anaesthetic without complication.",
                "Next of kin is {PERSON_2}, telephone {PHONE_1}. The patient's employer, {ORG_1}, has asked for a "
                "fitness note.",
            ),
            "indirect": (
                "The patient asked for privacy because {PERSON_1.first} is {INDIRECT_1} and is easily recognised.",
                "Staff should be aware that this is {INDIRECT_1}; visitors have been asking questions.",
            ),
            "close": (
                "Outpatient review at the {PLACE_1} clinic in six weeks. Consultant: {PERSON_3}.",
                "Copy sent to the family doctor, Dr. {PERSON_3.last}, in {PLACE_1}.",
            ),
        },
        "contract_clause": {
            "open": (
                "LEASE ADDENDUM. Landlord: {ORG_1}. Tenant: {PERSON_1}. Premises: {ADDRESS_1}.",
                "Section 4. Guarantor. {PERSON_1}, born {DATE_1}, guarantees the obligations of the borrower under "
                "this agreement.",
            ),
            "body": (
                "Payments are collected by direct debit from account {ACCOUNT_1} on the first working day of each "
                "month.",
                "The signatory may be contacted on {PHONE_1} or at {EMAIL_1} with two days' notice.",
            ),
            "indirect": (
                "The signatory is {INDIRECT_1}; the other party agrees to keep the existence of this document "
                "confidential.",
                "Because the signatory is {INDIRECT_1}, copies of this document are restricted to named officers.",
            ),
            "close": (
                "Witnessed by {PERSON_2} at {PLACE_1}.",
                "Executed in two copies. Identity verified against document {ID_1} by {PERSON_2}.",
            ),
        },
        "support_chat": {
            "open": (
                "User: hello, I can't log in to my account\nSupport: Happy to help. What name is the account under?\n"
                "User: {PERSON_1}",
                "Support: You're through to {ORG_1}. How can I help?\n"
                "User: {PERSON_1} here, I need to change my details.",
            ),
            "body": (
                "Support: For security, what is your date of birth?\nUser: {DATE_1}\nSupport: Thanks, that matches.",
                "User: Please send the replacement card to {ADDRESS_1}.\n"
                "Support: Done. We'll text {PHONE_1} when it ships.",
            ),
            "indirect": (
                "User: One thing, I'm {INDIRECT_1}, so please don't leave messages with anyone else.\n"
                "Support: Noted on the account.",
                "User: Around here I'm known as {INDIRECT_1}. I don't want this getting out.\nSupport: It won't.",
            ),
            "close": (
                "Support: Your reference is {ID_1}. Anything else today?\nUser: That's all.",
                "Support: I've emailed a summary to {EMAIL_1}. Goodbye, {PERSON_1.first}.\nUser: Bye.",
            ),
        },
        "hr_note": {
            "open": (
                "Exit interview summary: {PERSON_1}, {ORG_1}, {PLACE_1} site.",
                "Performance review notes for {PERSON_1} (staff number {ID_1}).",
            ),
            "body": (
                "{PERSON_1.first} reports to {PERSON_2} and has missed two deadlines this quarter, citing a family "
                "illness. A reduced workload was agreed until the end of the month.",
                "Final pay and unused leave will be transferred to account {ACCOUNT_1}. Forwarding address: "
                "{ADDRESS_1}.",
            ),
            "indirect": (
                "Colleagues mostly know {PERSON_1.first} as {INDIRECT_1}, so rumours spread quickly.",
                "As the employee is {INDIRECT_1}, any announcement must be cleared first.",
            ),
            "close": (
                "Recorded by {PERSON_3}. Contact for queries: {PHONE_1}.",
                "Reviewed and signed off by {PERSON_3}.",
            ),
        },
    },
}

# Level 3 adds these to a document: tricky spellings and relatives ("hard"), indirect identifiers of other
# people ("other") and text that is not private ("keep"). The composer numbers the N of {INDIRECT_N} and {KEEP_N}.
HARD_FRAGMENTS: dict[str, dict[str, dict[str, tuple[str, ...]]]] = {
    "train": {
        "email": {
            "hard": (
                "P.S. {KIN_1}, who shares the house with {PERSON_1.first}, can sign for the parcel. "
                "{KIN_1.first} is home most mornings.",
                "If the line is busy, try {PHONE_2.plain} again later or write to {EMAIL_1.spoken}. "
                "I copied {PERSON_5.initial} from {ORG_1.short} as well.",
                "FYI the old file is still under {PERSON_1.reversed}, and the scanned form reads "
                "{PERSON_1.upper}, born {DATE_1.words}.",
            ),
            "other": (
                "The request first came through a neighbour, {INDIRECT_N}, who asked not to be quoted.",
                "I heard about this from {PERSON_6.first}, who is {INDIRECT_N}, so it will not stay quiet for long.",
                "Please do not involve the landlord, {INDIRECT_N}, at this stage.",
            ),
            "keep": (
                "For context, {PERSON_1.first}'s partner is {KEEP_N.desc}, and the amount in "
                "question is {KEEP_N.amount}.",
                "The form has to reach {KEEP_N.public} {KEEP_N.time}, so there is some urgency.",
                "I need a reply {KEEP_N.time}; the fee of {KEEP_N.amount} is the same for everyone.",
            ),
        },
        "medical_note": {
            "hard": (
                "Wristband reads {PERSON_1.upper}. Next of kin: {KIN_1}, who lives nearby; "
                "{KIN_1.first} holds the spare key.",
                "Pharmacy callback number {PHONE_2.plain}. Patient portal login is {EMAIL_1.spoken}.",
                "Previous records are filed under {PERSON_1.reversed}, date of birth "
                "{DATE_1.words}, at {ORG_2.short}.",
            ),
            "other": (
                "The patient was brought in by a friend, {INDIRECT_N}, who waited outside.",
                "The patient's carer is {INDIRECT_N} and should be phoned before any home visit.",
                "A relative, {INDIRECT_N}, has power of attorney and attends most appointments.",
            ),
            "keep": (
                "Occupation of spouse: {KEEP_N.desc}. Next appointment {KEEP_N.time}.",
                "The form for {KEEP_N.public} is attached; the charge today was {KEEP_N.amount}.",
                "The patient's partner describes work as routine, being {KEEP_N.desc}, and can attend {KEEP_N.time}.",
            ),
        },
        "contract_clause": {
            "hard": (
                "The Contractor's signature block shall read {PERSON_1.upper}. Invoices "
                "are addressed to {PERSON_1.reversed}.",
                "The Contractor's spouse, {KIN_1}, consents to this agreement. "
                "{KIN_1.first} has taken independent advice.",
                "Urgent notices may also be given by telephone on {PHONE_2.plain} or to "
                "{EMAIL_1.spoken}. The Company's contact is {PERSON_5.initial}.",
            ),
            "other": (
                "The Contractor's guarantor, who is {INDIRECT_N}, signs separately.",
                "The introduction was made by a third party, {INDIRECT_N}, who receives no fee.",
                "The premises are owned by {INDIRECT_N}, who is not a party to this agreement.",
            ),
            "keep": (
                "A late fee of {KEEP_N.amount} applies to any invoice not settled {KEEP_N.time}.",
                "The Contractor's assistant is {KEEP_N.desc} and is not a senior officer of the Company.",
                "Any filing with {KEEP_N.public} is the Company's responsibility and costs {KEEP_N.amount}.",
            ),
        },
        "support_chat": {
            "hard": (
                "Customer: sorry, typing on my phone. it's {PERSON_1.lower} again, number is "
                "{PHONE_2.plain}\n"
                "Agent: No problem, I have that.",
                "Agent: I also see {KIN_1} on the account.\n"
                "Customer: Yes, we share it. {KIN_1.first} can approve changes too.",
                "Customer: My email is {EMAIL_1.spoken}, the form keeps rejecting it.\n"
                "Agent: Thanks, I've entered it for you under {PERSON_1.reversed}.",
            ),
            "other": (
                "Customer: My neighbour had the same fault. He's {INDIRECT_N}, you may have "
                "spoken to him.\n"
                "Agent: I can't discuss other customers.",
                "Customer: The technician you sent was {INDIRECT_N}, very kind man.\nAgent: I'll pass that on.",
                "Customer: The account was opened by my late father, {INDIRECT_N}.\nAgent: I'm sorry for your loss.",
            ),
            "keep": (
                "Customer: My husband is just {KEEP_N.desc}, we can't afford {KEEP_N.amount} "
                "for a call-out.\n"
                "Agent: I understand.",
                "Agent: The refund of {KEEP_N.amount} will arrive {KEEP_N.time}.\nCustomer: Great.",
                "Customer: Do I have to report this to {KEEP_N.public}?\nAgent: No, that isn't needed.",
            ),
        },
        "hr_note": {
            "hard": (
                "Payroll lists the employee as {PERSON_1.reversed}; the badge reads {PERSON_1.upper}.",
                "{KIN_1}, a sibling of the employee, works in the same building. {KIN_1.first} is "
                "not involved in this case.",
                "Out-of-hours contact: {PHONE_2.plain}, or {EMAIL_1.spoken}. Union "
                "representative: {PERSON_5.initial}.",
            ),
            "other": (
                "The complaint was witnessed by a contractor, {INDIRECT_N}, who gave a short statement.",
                "The employee's partner is {INDIRECT_N}, which adds to the sensitivity.",
                "The previous manager, {INDIRECT_N}, left no handover notes.",
            ),
            "keep": (
                "The employee's sister is {KEEP_N.desc}. The retention bonus of {KEEP_N.amount} is unaffected.",
                "A report to {KEEP_N.public} is due {KEEP_N.time}.",
                "The employee's representative, {KEEP_N.desc}, asked for the meeting to take place {KEEP_N.time}.",
            ),
        },
    },
    "eval": {
        "email": {
            "hard": (
                "The membership card was printed as {PERSON_1.upper} and the mailing list has "
                "{PERSON_1.reversed}; both are the same member.",
                "{KIN_1} is the joint member on this file. Post for {KIN_1.first} goes to the same place.",
                "Voicemail on {PHONE_2.plain} is full, so I wrote to {EMAIL_1.spoken} instead and "
                "copied {PERSON_5.initial}.",
            ),
            "other": (
                "The tip came from someone in the same street, {INDIRECT_N}, and should be treated carefully.",
                "{PERSON_6.first}, {INDIRECT_N}, already knows about it.",
                "Keep the former treasurer, {INDIRECT_N}, out of the loop for now.",
            ),
            "keep": (
                "As the partner of {KEEP_N.desc}, {PERSON_1.first} qualifies for the standard rate "
                "of {KEEP_N.amount}.",
                "We need an answer {KEEP_N.time} because {KEEP_N.public} has asked for the figures.",
                "The yearly subscription is {KEEP_N.amount}, due {KEEP_N.time}.",
            ),
        },
        "medical_note": {
            "hard": (
                "Label on the sample: {PERSON_1.upper}. Lives with {KIN_1}; {KIN_1.first} manages the medication.",
                "Earlier notes exist under {PERSON_1.reversed} (born {DATE_1.words}), held by {ORG_1.short}.",
                "Results line: {PHONE_2.plain}. Written copies to {EMAIL_1.spoken}.",
            ),
            "other": (
                "Accompanied by a lodger, {INDIRECT_N}, who gave the history.",
                "The referring clinician is {INDIRECT_N} and asked to be kept informed.",
                "The patient's landlady, {INDIRECT_N}, raised the alarm.",
            ),
            "keep": (
                "Partner works as {KEEP_N.desc}. Fit to return to work {KEEP_N.time}.",
                "A letter from {KEEP_N.public} is on file; the transport cost was {KEEP_N.amount}.",
                "Review {KEEP_N.time}; the patient's daughter, {KEEP_N.desc}, will bring the patient in.",
            ),
        },
        "contract_clause": {
            "hard": (
                "In the schedule the signatory appears as {PERSON_1.upper} and in the "
                "register as {PERSON_1.reversed}.",
                "{KIN_1}, the signatory's sibling, is joint occupier. {KIN_1.first} signs the inventory only.",
                "Service of documents by telephone message to {PHONE_2.plain} or by email "
                "to {EMAIL_1.spoken} is valid. Enquiries to {PERSON_5.initial}.",
            ),
            "other": (
                "The adjoining unit is let to {INDIRECT_N}, whose access rights are unchanged.",
                "The deposit was lent by {INDIRECT_N}, who has no claim under this document.",
                "The witness is {INDIRECT_N} and acts in a personal capacity.",
            ),
            "keep": (
                "The signatory's co-tenant is {KEEP_N.desc} and enters this document as a private individual.",
                "An administration charge of {KEEP_N.amount} is payable {KEEP_N.time}.",
                "A copy goes to {KEEP_N.public}; the copying charge of {KEEP_N.amount} falls to the other party.",
            ),
        },
        "support_chat": {
            "hard": (
                "User: btw the card says {PERSON_1.upper} but i always write {PERSON_1.lower} "
                "lol\n"
                "Support: Either is fine.",
                "User: {KIN_1} is on the account too, can {KIN_1.first} pick it up?\nSupport: Yes, with photo ID.",
                "User: you can also reach me on {PHONE_2.plain} or {EMAIL_1.spoken}\nSupport: Added both.",
            ),
            "other": (
                "User: The man who sold it to me is {INDIRECT_N}, he said you'd sort it.\n"
                "Support: Let me check what we can do.",
                "User: My flatmate is {INDIRECT_N} and uses the same login.\nSupport: Each person needs their own.",
                "User: I got your number from {INDIRECT_N}.\nSupport: Glad they passed it on.",
            ),
            "keep": (
                "User: My wife is {KEEP_N.desc}, so we need this done {KEEP_N.time}.\nSupport: That works.",
                "Support: There's a fee of {KEEP_N.amount} for a replacement.\nUser: Fine.",
                "User: Will {KEEP_N.public} be told about this?\nSupport: No, it stays with us.",
            ),
        },
        "hr_note": {
            "hard": (
                "The contract names {PERSON_1.reversed}; the door pass was issued to {PERSON_1.upper}.",
                "A relative, {KIN_1}, is employed on the same site. {KIN_1.first} has been told nothing.",
                "Personal mobile {PHONE_2.plain}; private email {EMAIL_1.spoken}. Staff council "
                "contact: {PERSON_5.initial}.",
            ),
            "other": (
                "The grievance names a supplier, {INDIRECT_N}, as a witness.",
                "The employee shares a house with {INDIRECT_N}, who has already phoned the office twice.",
                "A former colleague, {INDIRECT_N}, wrote in support.",
            ),
            "keep": (
                "Spouse's occupation: {KEEP_N.desc}. Outstanding expenses of {KEEP_N.amount} will "
                "be paid {KEEP_N.time}.",
                "The notification to {KEEP_N.public} goes out {KEEP_N.time}.",
                "The note-taker, {KEEP_N.desc}, has no stake in the outcome.",
            ),
        },
    },
}
