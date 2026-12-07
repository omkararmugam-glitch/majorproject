---
id: MAN-BESS-CV500
title: Cellvane CV-500 Battery Container Technical Manual (fictional equipment)
doc_type: manual
asset_type: bess
version: "1.4"
effective_date: 2023-08-20
supersedes: null
synthetic: true
---
# MAN-BESS-CV500: Cellvane CV-500 Battery Container, Technical Manual

> SYNTHETIC DOCUMENT. The Cellvane CV-500 is a fictional product invented for GridMind AI testing. This is not a real manufacturer's manual. All values are illustrative.

## 1. Product overview

1.1 The Cellvane CV-500 is a 20-foot battery container with a usable energy of 5 MWh and a rated power of 2.5 MW (0.5C).

1.2 The cell chemistry is lithium iron phosphate (LFP), which has a higher thermal runaway onset temperature than nickel-based chemistries but still releases flammable gas in thermal runaway.

1.3 The container holds 10 racks. Each rack has its own DC contactor and DC isolating switch.

1.4 Round-trip efficiency at the DC terminals is 88 percent at 0.5C.

## 2. Electrical limits

2.1 The DC operating voltage range is 1040 V to 1500 V.

2.2 Cell voltage limits: maximum 3.65 V, minimum 2.5 V. The BMS opens the rack contactor if either limit is crossed.

## 3. Thermal management

3.1 The HVAC keeps cell temperatures in the optimal band of 15 °C to 35 °C.

3.2 The container may operate in ambient temperatures from −20 °C to +50 °C. Above 45 °C ambient, power is limited to 50 percent of rated power.

3.3 The HVAC has two redundant units; a single unit failure raises alarm B-40 but does not stop the container.

## 4. Safety systems

4.1 Off-gas detection: two hydrogen sensors near the ceiling.

4.2 Fire suppression: an aerosol suppression system released automatically by two-zone smoke detection, or manually from the door panel.

4.3 Deflagration vent panels in the roof open at a low overpressure to relieve an internal gas ignition upwards.

4.4 Exhaust ventilation starts automatically on off-gas detection to keep gas concentration below the lower explosive limit.

## 5. Alarm codes

5.1 B-11 Cell overvoltage (above 3.65 V). Rack contactor opens.

5.2 B-12 Cell undervoltage (below 2.5 V). Rack contactor opens; the rack must not be recharged before a technician inspection.

5.3 B-23 Cell over-temperature. The temperature threshold is configured by the operator (see the operator's BESS operating procedure).

5.4 B-31 Off-gas detected. Exhaust ventilation starts. Follow the operator's emergency procedure.

5.5 B-40 HVAC unit failure.

5.6 B-52 Insulation monitoring fault on the DC bus (below 50 kΩ).

## 6. Warranty and life

6.1 Warranted life is 6000 full equivalent cycles or 15 years, whichever comes first, with end of life defined as 70 percent of initial capacity.

6.2 The warranty requires that the operator keeps the average cell temperature below 30 °C over each year and keeps BMS logs.

## 7. Maintenance

7.1 HVAC filters are replaced every 3 months.

7.2 Fire suppression and gas detection are inspected and tested every 12 months by a certified contractor.
