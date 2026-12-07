---
id: SOP-BESS-02-R1
title: BESS Routine Operation, State-of-Charge Limits and Inspection (Revision 1)
doc_type: sop
asset_type: bess
version: "1.0"
effective_date: 2022-03-01
supersedes: null
synthetic: true
---
# SOP-BESS-02 Revision 1: BESS Routine Operation, State-of-Charge Limits and Inspection

> SYNTHETIC DOCUMENT. Written for GridMind AI development and testing. It is not a real operating procedure, standard or regulation. All values are illustrative.
> STATUS: Superseded by SOP-BESS-02-R2 (effective 2024-06-01). Kept for historical reference only.

## 1. Purpose and scope

1.1 This procedure defines normal operating limits, monitoring and routine inspection of lithium-ion BESS containers.

## 2. Operating limits

2.1 State of charge (SOC) is kept between 10 percent and 90 percent in normal operation. Use outside this window requires approval from the Asset Manager.

2.2 The cell temperature alarm is set at 45 °C.

2.3 The cell voltage deviation alarm is raised when the difference between the highest and lowest cell voltage in a rack exceeds 50 mV.

2.4 Maximum continuous charge and discharge rate is 1C.

## 3. Monitoring

3.1 The battery management system (BMS) reports cell voltages, temperatures and SOC to SCADA every 60 seconds.

3.2 The control room reviews rack temperature spread daily. A spread of more than 8 °C between racks is investigated.

## 4. Inspection

4.1 A visual inspection of each container is carried out monthly: doors and seals, HVAC operation, fire detection panel status, signs of leakage or swelling.

4.2 HVAC filters and the condensate drain are checked quarterly.

4.3 A full capacity test is carried out once a year.

4.4 Thermographic inspection of DC busbars and cable terminations is carried out annually.

## 5. Abnormal conditions

5.1 On a cell temperature alarm the affected rack is taken offline and the HVAC status is checked.

5.2 Any off-gas alarm is handled under SOP-BESS-01.

## 6. Records

6.1 Monthly inspection records are kept in the CMMS. Capacity test results are compared with the warranty curve.

6.2 Records are retained for the life of the asset plus 2 years.

## 7. Safety

7.1 Opening a battery rack or DC panel requires a permit under SOP-PTW-01. Racks remain energised even when the container is disconnected from the grid; isolation is at the rack DC switch.

7.2 Insulated tools rated for 1500 V DC are used for all work on racks.

7.3 Nobody works alone inside a BESS container. A second person remains at the door with a radio.

7.4 Before entering a container, the off-gas reading on the external display is checked and must read zero percent LEL.

7.5 Fire extinguishers at the container door are checked monthly as part of the visual inspection.
