---
id: SOP-SOL-04
title: Insulation Resistance and Earth Fault Testing of PV Arrays
doc_type: sop
asset_type: solar
version: "1.0"
effective_date: 2023-09-01
supersedes: null
synthetic: true
---
# SOP-SOL-04: Insulation Resistance and Earth Fault Testing of PV Arrays

> SYNTHETIC DOCUMENT. Written for GridMind AI development and testing. It is not a real operating procedure, standard or regulation. All values are illustrative.

## 1. Purpose and scope

1.1 This procedure describes insulation resistance (IR) testing of PV strings and the investigation of earth faults reported by inverters, for example alarm E-204 on the Solvaran HX-250.

1.2 Testing is intrusive electrical work. It is performed only by an authorised person under a permit-to-work (SOP-PTW-01) with the string isolated.

## 2. When to test

2.1 Every string is tested once a year as routine preventive maintenance.

2.2 A string is tested within 48 hours after an inverter reports an insulation fault (Riso below 100 kΩ), and before that inverter is returned to service.

2.3 A string is tested after any module, cable or connector on it has been replaced.

## 3. Preconditions

3.1 The string is isolated: inverter AC breaker and DC isolator open, string fuses removed at the combiner box, and the string positive and negative conductors disconnected.

3.2 Relative humidity must not exceed 85 percent, and modules must be dry. Morning dew gives falsely low readings.

3.3 Surge protection devices on the string are disconnected during the test so they do not conduct.

3.4 Because modules generate voltage whenever illuminated, the string remains live at its open-circuit voltage even when isolated. Conductors are treated as live throughout the test.

## 4. Test method

4.1 The test voltage is 1000 V DC for strings rated up to 1000 V, and 1500 V DC for strings rated above 1000 V and up to 1500 V.

4.2 The test is applied between the shorted positive and negative conductors and earth, for 60 seconds. The reading at 60 seconds is recorded.

4.3 Module temperature and ambient humidity are recorded with each reading so that results can be compared year to year.

4.4 After the test, the string is discharged through the tester before connections are restored.

## 5. Acceptance criteria

5.1 An insulation resistance of 1 MΩ or more passes.

5.2 A reading below 1 MΩ fails. The string stays isolated and the fault is located by testing sections of the string (split-half method).

5.3 A reading that has fallen by more than 50 percent compared with the previous annual result, even if still above 1 MΩ, is recorded as a warning and the string is retested within 3 months.

## 6. Typical causes of earth faults

6.1 Damaged cable insulation at clamps or sharp edges of mounting structures.

6.2 Water ingress into connectors or junction boxes.

6.3 Rodent damage to cables in cable trays.

6.4 Cracked module backsheets.

## 7. Return to service

7.1 The string is reconnected only when it passes Section 5.1. The permit is then cancelled under SOP-PTW-01.

7.2 The inverter insulation alarm is reset by a technician on site, never remotely, as required by SOP-SOL-02 clause 3.4.

7.3 Results are entered in the CMMS within 2 working days.
