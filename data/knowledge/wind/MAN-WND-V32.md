---
id: MAN-WND-V32
title: Ventaro V32 3.2 MW Wind Turbine Operation Manual (fictional equipment)
doc_type: manual
asset_type: wind
version: "2.1"
effective_date: 2022-04-15
supersedes: null
synthetic: true
---
# MAN-WND-V32: Ventaro V32 3.2 MW Wind Turbine, Operation Manual

> SYNTHETIC DOCUMENT. The Ventaro V32 is a fictional product invented for GridMind AI testing. This is not a real manufacturer's manual. All values are illustrative.

## 1. Main data

1.1 Rated power is 3.2 MW at a rated wind speed of 11.5 m/s.

1.2 Rotor diameter is 130 m; standard hub height is 110 m.

1.3 Rated rotor speed is 12.1 rpm. The generator is a doubly-fed induction generator with 690 V stator output.

1.4 Design life is 25 years for wind class IIA.

## 2. Operating envelope

2.1 Cut-in wind speed is 3 m/s.

2.2 Cut-out wind speed is 25 m/s, measured as a 10-minute average. After a high-wind cut-out, the turbine restarts automatically when the 10-minute average falls below 20 m/s.

2.3 A gust of more than 30 m/s over 3 seconds also causes a shutdown.

2.4 Survival wind speed (parked) is 52.5 m/s.

2.5 Operating ambient temperature is −20 °C to +40 °C. Below −20 °C the turbine pauses; a cold-climate option extends the range to −30 °C.

## 3. Protection functions

3.1 Rotor overspeed trip at 14.5 rpm. An overspeed trip requires an on-site inspection before restart.

3.2 Yaw misalignment alarm when the nacelle is more than 8 degrees off the wind direction for more than 10 minutes.

3.3 Tower vibration trip when acceleration exceeds 0.25 g at the tower top.

3.4 Pitch system: each blade has an independent pitch drive with a battery backup that can feather the blade to 90 degrees on loss of grid.

## 4. Status codes

4.1 S-21 Grid loss. The turbine feathers its blades and waits for the grid. It restarts automatically 5 minutes after the grid returns.

4.2 S-45 Pitch fault. The turbine stops. Remote reset is allowed once; a second S-45 within 24 hours requires a site visit.

4.3 S-63 Rotor overspeed. On-site inspection required before restart.

4.4 S-70 High wind cut-out. Informational; automatic restart (see 2.2).

4.5 S-88 Gearbox bearing over-temperature. Follow the operator's gearbox procedure (in the operating fleet: SOP-WND-02).

## 5. Service

5.1 Scheduled service is every 6 months, alternating between a minor and a major service.

5.2 Main bearing grease is replenished at every service; the automatic lubrication reservoir holds enough for 6 months.

5.3 Blade bolts are torque-checked at the first service and then every 2 years.

## 6. Safety

6.1 The turbine has an emergency stop button at the tower base, in the nacelle and in the hub. Pressing any of them stops the turbine and keeps it stopped until reset locally.

6.2 Before entering the hub, engage the rotor lock as described in the operator's climbing and rescue procedure.
