---
id: SOP-BESS-01
title: BESS Thermal Runaway and Fire Emergency Response
doc_type: sop
asset_type: bess
version: "2.0"
effective_date: 2024-05-01
supersedes: null
synthetic: true
---
# SOP-BESS-01: BESS Thermal Runaway and Fire Emergency Response

> SYNTHETIC DOCUMENT. Written for GridMind AI development and testing. It is not a real operating procedure, standard or regulation. All values are illustrative.

## 1. Purpose and scope

1.1 This procedure defines the emergency response to off-gas detection, thermal runaway, smoke or fire in a battery energy storage system (BESS) container, including the Cellvane CV-500 (MAN-BESS-CV500).

1.2 Lithium-ion thermal runaway releases flammable and toxic gases. The main hazard to people is an explosion when a container full of gas is opened. This procedure therefore puts distance and gas control before firefighting.

## 2. Detection stages

2.1 Stage 1: off-gas (hydrogen) detection at 10 percent of the lower explosive limit (LEL), or a cell temperature rising faster than 1 °C per minute. The control room is alerted and the affected racks are taken offline.

2.2 Stage 2: off-gas detection at 25 percent LEL, smoke detection, or the container's fire suppression system releasing. This is a confirmed emergency.

## 3. Immediate actions at Stage 2

3.1 The control room operator activates the BESS emergency shutdown (ESD) from SCADA. This is a human action; it is never triggered by a decision-support recommendation alone.

3.2 Fire services are called immediately and told that the incident involves a lithium-ion battery system.

3.3 An exclusion zone of at least 30 m around the container is established. Nobody approaches the container except trained fire crews.

3.4 Container doors must NOT be opened. Opening admits oxygen and can ignite accumulated gas. The deflagration vents and the exhaust ventilation are designed to manage the gas with doors closed.

3.5 Adjacent containers within 10 m are discharged to below 30 percent state of charge, if it is safe to do so from the control room, to reduce the energy available if fire spreads.

## 4. Incident management

4.1 The event is a Severity 1 incident under SOP-INC-01. The Duty Manager is notified immediately and the Head of Operations within 15 minutes.

4.2 The regulator is notified as required by REG-GERC-01.

4.3 An incident log is kept with times of alarms, actions and communications with fire services.

## 5. Monitoring after the event

5.1 The container is monitored for at least 24 hours after the last sign of thermal activity, because re-ignition is common.

5.2 Re-entry is allowed only when off-gas concentration is below 10 percent LEL, the highest measured cell temperature is below 50 °C, and the fire officer in charge has given approval.

5.3 Damaged modules are treated as hazardous waste and removed by a specialist contractor.

## 6. Training and drills

6.1 Every BESS site runs an emergency drill with the local fire service at least once a year.

6.2 Operators review this procedure every 6 months.

## 7. Limits of automated advice

7.1 GridMind and similar tools may recognise alarm patterns and recommend this procedure. Shutdown, discharge and re-entry decisions are taken by humans.
