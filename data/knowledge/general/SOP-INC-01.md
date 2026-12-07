---
id: SOP-INC-01
title: Incident Response, Severity Classification and Escalation
doc_type: sop
asset_type: general
version: "3.0"
effective_date: 2024-01-15
supersedes: null
synthetic: true
---
# SOP-INC-01: Incident Response, Severity Classification and Escalation

> SYNTHETIC DOCUMENT. Written for GridMind AI development and testing. It is not a real operating procedure, standard or regulation. All values are illustrative.

## 1. Purpose and scope

1.1 This procedure defines how operational incidents at generation, storage and grid sites are classified, who is notified, how quickly, and how incidents are investigated.

1.2 It applies to all sites and to the central control room.

## 2. Severity classification

2.1 Severity 1: any injury requiring medical treatment, any fire, any uncontrolled release of hazardous substances, or a loss of more than 50 MW of generation or load.

2.2 Severity 2: a loss of generation or load from 10 MW to 50 MW, a protection maloperation or failure to trip, or a breach of a safety procedure without injury.

2.3 Severity 3: a loss of less than 10 MW, an equipment alarm requiring a site visit, or a minor environmental event such as a small contained oil spill.

2.4 When in doubt, the higher severity is chosen. Severity may be lowered later by the Duty Manager with a recorded reason.

## 3. Notification times

3.1 Severity 1: the Duty Manager is notified immediately (by phone, not by message) and the Head of Operations within 15 minutes. The regulator is notified within the time set by REG-GERC-01 (4 hours for Severity 1 events).

3.2 Severity 2: the Duty Manager is notified within 1 hour.

3.3 Severity 3: the event is logged in the incident system within the same shift and reviewed at the next daily operations meeting.

## 4. Escalation path

4.1 The escalation path is: control room operator, then Shift Control Engineer, then Duty Manager, then Head of Operations.

4.2 Safety matters (injury, near miss with high potential, procedure breaches) are also escalated to the HSE Manager.

4.3 Equipment condition matters (transformers, switchgear, BESS degradation) are also escalated to the Asset Manager of that asset.

4.4 If a person on the escalation path cannot be reached within 10 minutes, the next person on the path is called.

## 5. Investigation

5.1 A root cause analysis (RCA) is completed within 10 working days for every Severity 1 and Severity 2 incident.

5.2 Severity 3 incidents are trended monthly; three similar Severity 3 incidents within 90 days trigger an RCA.

5.3 Corrective actions from an RCA are tracked to closure in the CMMS.

## 6. Evidence preservation

6.1 SCADA logs, protection relay records and alarm lists covering the incident are preserved for at least 90 days, and for the duration of any investigation.

6.2 Damaged equipment is not repaired or discarded before the investigating engineer has released it.

## 7. Decision-support systems

7.1 Recommendations from GridMind or similar tools that were used during an incident are attached to the incident record together with their trace identifiers.

7.2 Automated tools may propose a severity level, but the severity is assigned by a person.

## 8. Training

8.1 All control room staff complete an incident classification exercise every 12 months.
