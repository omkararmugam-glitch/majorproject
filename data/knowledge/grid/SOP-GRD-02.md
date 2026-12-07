---
id: SOP-GRD-02
title: Frequency and Voltage Excursion Response
doc_type: sop
asset_type: grid
version: "1.2"
effective_date: 2023-07-01
supersedes: null
synthetic: true
---
# SOP-GRD-02: Frequency and Voltage Excursion Response

> SYNTHETIC DOCUMENT. Written for GridMind AI development and testing. It describes a fictional 50 Hz grid; it is not a real grid code, operating procedure or regulation. All values are illustrative.

## 1. Purpose and scope

1.1 This procedure tells the control room how to respond when system frequency or voltage at the point of connection (PoC) leaves its normal range.

## 2. Frequency bands

2.1 Nominal frequency is 50.0 Hz. The normal operating band is 49.8 Hz to 50.2 Hz.

2.2 Alert band: 49.5 Hz to 49.8 Hz, or 50.2 Hz to 50.5 Hz. The control room logs the event, checks that frequency-responsive plant (BESS, wind and solar with frequency control) is responding, and informs the Shift Control Engineer.

2.3 Emergency band: below 49.5 Hz or above 50.5 Hz. The Shift Control Engineer follows the instructions of the transmission system operator and prepares to change dispatch.

2.4 Under-frequency load shedding stage 1 operates automatically at 49.2 Hz. Load shedding is done by protection relays, not by the control room operator.

## 3. Response of storage and renewables

3.1 BESS units providing fast frequency response must deliver their full contracted power within 1 second of the frequency crossing 49.7 Hz or 50.3 Hz.

3.2 Wind and solar plants with frequency control reduce output by 40 percent of available power per 1 Hz above 50.2 Hz (droop response), automatically.

3.3 Manual changes of set-points during an excursion are made only on instruction of the transmission system operator or the Shift Control Engineer.

## 4. Voltage limits

4.1 At 33 kV and 132 kV PoCs, normal voltage is within ±5 percent of nominal.

4.2 Voltage between ±5 percent and ±10 percent is allowed for at most 15 minutes. The control room adjusts reactive power and tap positions within that time.

4.3 Voltage outside ±10 percent is an emergency. Plant protection may disconnect generation automatically.

## 5. Reporting

5.1 Any frequency excursion outside 49.5 Hz to 50.5 Hz that lasts longer than 10 minutes is reported to the regulator within 24 hours, as required by REG-GERC-01.

5.2 Every excursion into the alert or emergency band is logged with start time, end time, minimum or maximum value and plant response.

## 6. Ride-through

6.1 Renewable plants must stay connected during voltage dips as described in REG-GERC-01; a plant that trips during a dip it should have ridden through is reported as a non-compliance.

## 7. Automated advice

7.1 GridMind may detect excursions and suggest which plants are not responding as expected. It does not change set-points.

## 8. Review

8.1 The Shift Control Engineer reviews every emergency-band event within 2 working days and records whether each plant's response met its contract.

8.2 Persistent poor response from a plant is raised with the plant's Asset Manager and tracked to closure.
