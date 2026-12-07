---
id: SOP-GRD-01-R2
title: Switching Programmes and Switching Instructions (Revision 2)
doc_type: sop
asset_type: grid
version: "2.0"
effective_date: 2024-04-01
supersedes: SOP-GRD-01-R1
synthetic: true
---
# SOP-GRD-01 Revision 2: Switching Programmes and Switching Instructions

> SYNTHETIC DOCUMENT. Written for GridMind AI development and testing. It is not a real operating procedure, standard or regulation. All values are illustrative.
> STATUS: Current revision. Supersedes SOP-GRD-01-R1 (2021-01-10).

## 1. Purpose and scope

1.1 This procedure governs the preparation, checking and execution of switching programmes on the 33 kV and 132 kV networks connecting generation sites to the grid.

1.2 Revision 2 follows an incident in which a programme prepared and checked by the same person contained a wrong device identifier.

## 2. Preparation

2.1 Switching programmes for planned work are prepared at least 48 hours before the planned start of switching.

2.2 The programme is written by one Authorised Person and independently checked by a second Authorised Person. The same person may not both write and check a programme (two-person verification).

2.3 The programme lists every step in order, the location, the device identifier and the expected state after the step.

## 3. Validity

3.1 A switching programme remains valid for 72 hours from the time it was checked. After that it must be checked again.

## 4. Execution

4.1 Instructions are passed between the Control Engineer and the person at site over a recorded line.

4.2 Three-way communication is used: the Control Engineer gives the instruction, the person at site repeats it back, and the Control Engineer confirms the repeat-back is correct before the step is carried out.

4.3 Before each step the Control Engineer confirms on SCADA that the device states match the expected state after the previous step.

4.4 Earths are applied only after the circuit has been proved dead with an approved voltage indicator at the point of work.

4.5 Any deviation from the programme stops switching. The programme is amended and independently rechecked before switching continues.

## 5. Emergency switching

5.1 In an emergency the Control Engineer may issue switching instructions without a written programme to protect people or equipment. The instructions are documented within 2 hours.

## 6. Automated systems

6.1 Decision-support and AI systems may draft or check a switching programme against the network model, and may flag inconsistencies. They must never execute a switching step, and their output must be reviewed by an Authorised Person.

## 7. Records

7.1 Completed programmes and the recorded communications are retained for 5 years.

## 8. Changes from Revision 1

8.1 Preparation lead time increased from 24 hours to 48 hours.

8.2 Two-person verification is mandatory; self-checking after a break is no longer allowed.

8.3 Programme validity reduced from 7 days to 72 hours.

8.4 Telephone with repeat-back replaced by a recorded line with three-way communication and SCADA state confirmation before each step.

8.5 Emergency switching must be documented within 2 hours instead of before the end of the shift; retention increased from 3 to 5 years.
