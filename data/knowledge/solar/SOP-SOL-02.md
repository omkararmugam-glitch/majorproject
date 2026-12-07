---
id: SOP-SOL-02
title: String and Central Inverter Fault Response
doc_type: sop
asset_type: solar
version: "1.1"
effective_date: 2023-01-15
supersedes: null
synthetic: true
---
# SOP-SOL-02: String and Central Inverter Fault Response

> SYNTHETIC DOCUMENT. Written for GridMind AI development and testing. It is not a real operating procedure, standard or regulation. All values are illustrative.

## 1. Purpose and scope

1.1 This procedure tells the control room and site technicians how to respond to inverter alarms and trips at solar plants. It applies to string inverters and to central inverters such as the Solvaran HX-250 (see MAN-SOL-HX250).

1.2 Remote actions described here are performed by a human operator in the control room. Decision-support tools may suggest a response but may not issue commands to an inverter.

## 2. Alarm classes

2.1 Class A alarms are trips with a safety implication: insulation fault, arc fault, DC overvoltage, internal overtemperature and fire alarm.

2.2 Class B alarms cause derating or a loss of production without a safety implication: fan failure, communication loss with power still exported, temperature derating.

2.3 Class C alarms are informational: firmware notices, filter cleaning reminders and minor sensor deviations.

## 3. Response times and remote reset

3.1 Class A alarms must be acknowledged in the control room within 5 minutes, and a technician must be on site within 4 hours.

3.2 Class B alarms must be acknowledged within 30 minutes and investigated within 2 working days.

3.3 An inverter that trips may be restarted automatically or remotely at most 3 times within 60 minutes. After the third failed restart it is locked out and a technician is dispatched.

3.4 An insulation fault alarm with a measured insulation resistance (Riso) below 100 kΩ must never be reset remotely. The fault indicates a possible earth fault on the DC side and is treated as a Class A alarm until a technician has tested the array under SOP-SOL-04.

3.5 Trips caused by grid over- or under-voltage, or by grid frequency outside the inverter's limits, may be reset remotely once the grid has been stable within normal limits for 10 minutes.

## 4. Isolation for work

4.1 Opening an inverter enclosure requires a permit-to-work under SOP-PTW-01.

4.2 The isolation sequence is: open the AC output breaker first, then open the DC isolator, then wait at least 5 minutes for the DC-link capacitors to discharge, then prove dead with an approved voltage tester before touching any conductor.

4.3 Restoration follows the reverse order: DC isolator closed first, then the AC breaker, only after the permit has been cancelled.

## 5. Patterns that change the response

5.1 If three or more inverters in the same block trip within one hour, the cause is likely in the AC collection system or the grid connection. The event is escalated to the Shift Control Engineer and treated under SOP-INC-01 rather than handled inverter by inverter.

5.2 Repeated temperature derating on hot days (ambient above 45 °C) is a Class B issue: check filters, fans and enclosure ventilation before assuming a component failure.

## 6. Spares and records

6.1 A spare pool of at least 2 percent of installed string inverters (minimum one unit) is held at each site.

6.2 Every alarm, reset attempt and dispatch is recorded in the CMMS with the alarm code, the time of acknowledgement and the name of the operator.
