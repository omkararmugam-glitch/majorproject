---
id: MAN-SOL-HX250
title: Solvaran HX-250 Central Inverter Operation and Maintenance Manual (fictional equipment)
doc_type: manual
asset_type: solar
version: "3.2"
effective_date: 2023-05-10
supersedes: null
synthetic: true
---
# MAN-SOL-HX250: Solvaran HX-250 Central Inverter, Operation and Maintenance Manual

> SYNTHETIC DOCUMENT. The Solvaran HX-250 is a fictional product invented for GridMind AI testing. This is not a real manufacturer's manual. All values are illustrative.

## 1. Product overview

1.1 The Solvaran HX-250 is a three-phase central inverter for utility-scale PV plants with a rated AC output of 250 kVA.

1.2 The AC output is 690 V, 50 Hz, connected to the plant medium-voltage transformer.

1.3 Maximum conversion efficiency is 98.6 percent; European-weighted efficiency is 98.2 percent.

## 2. DC input limits

2.1 The permissible DC input voltage range is 580 V to 1500 V. Exceeding 1500 V DC raises alarm E-101 and the inverter disconnects.

2.2 The MPP tracking range is 600 V to 1300 V.

2.3 Maximum DC input current is 450 A.

## 3. Environmental limits

3.1 The operating ambient temperature range is −25 °C to +60 °C.

3.2 Above 45 °C ambient the inverter derates its output by 2 percent of rated power for every degree Celsius, and raises warning W-510.

3.3 Maximum operating altitude without derating is 2000 m.

3.4 The enclosure is rated IP65 for the power section and IP54 for the cooling section.

## 4. Grid limits

4.1 The inverter disconnects if grid frequency leaves the range 47.5 Hz to 51.5 Hz and raises alarm E-317.

4.2 The inverter disconnects if AC voltage leaves ±15 percent of nominal for more than 2 seconds and raises alarm E-318.

4.3 Reconnection after a grid trip is automatic once the grid has been within limits for the configured reconnection delay (factory default 60 seconds). Plant operators may lengthen this delay to meet site procedures.

## 5. Alarm and warning codes

5.1 E-101 DC overvoltage. Class A. Check string design and cold-weather open-circuit voltage.

5.2 E-204 Insulation fault: the measured insulation resistance Riso is below 100 kΩ. Class A. Do not reset remotely; test the array.

5.3 E-317 Grid frequency out of range. Class A trip, may auto-reconnect.

5.4 E-318 Grid voltage out of range. Class A trip, may auto-reconnect.

5.5 E-402 Cooling fan failure. Class B. The inverter limits output to 50 percent of rated power until the fan is replaced.

5.6 W-510 Temperature derating active. Class B warning.

5.7 E-650 Arc fault detected on DC input. Class A. Manual reset on site only.

## 6. Maintenance schedule

6.1 Air filters are cleaned or replaced every 6 months, or every 3 months at dusty sites.

6.2 Cooling fans are replaced every 5 years as preventive maintenance.

6.3 DC-link capacitors are inspected every 2 years; capacitance loss of more than 10 percent from nominal requires replacement.

6.4 Torque of AC and DC terminals is checked annually with a calibrated torque wrench.

## 7. Safety

7.1 After the AC breaker and DC isolator are opened, wait at least 5 minutes before opening the power section door: the DC-link capacitors store hazardous energy.

7.2 The inverter has no user-serviceable parts in the power section. Only trained technicians working under a permit may open it.
