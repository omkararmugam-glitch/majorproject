---
id: SOP-BESS-02-R2
title: BESS Routine Operation, State-of-Charge Limits and Inspection (Revision 2)
doc_type: sop
asset_type: bess
version: "2.0"
effective_date: 2024-06-01
supersedes: SOP-BESS-02-R1
synthetic: true
---
# SOP-BESS-02 Revision 2: BESS Routine Operation, State-of-Charge Limits and Inspection

> SYNTHETIC DOCUMENT. Written for GridMind AI development and testing. It is not a real operating procedure, standard or regulation. All values are illustrative.
> STATUS: Current revision. Supersedes SOP-BESS-02-R1 (2022-03-01).

## 1. Purpose and scope

1.1 This procedure defines normal operating limits, monitoring and routine inspection of lithium-ion BESS containers.

1.2 Revision 2 narrows the SOC window and tightens thermal limits to extend cycle life, following capacity fade data from the first two years of operation.

## 2. Operating limits

2.1 State of charge (SOC) is kept between 15 percent and 85 percent in normal operation. Use outside this window for frequency response events is allowed for at most 30 minutes and is logged.

2.2 The cell temperature alarm is set at 40 °C. The cell temperature trip is set at 50 °C; a trip opens the rack DC contactors automatically through the BMS.

2.3 The cell voltage deviation alarm is raised when the difference between the highest and lowest cell voltage in a rack exceeds 30 mV.

2.4 Maximum continuous charge and discharge rate is 0.5C. Short bursts up to 1C are allowed for up to 15 minutes during frequency events.

## 3. Monitoring

3.1 The battery management system (BMS) reports cell voltages, temperatures and SOC to SCADA every 10 seconds.

3.2 The control room reviews rack temperature spread daily. A spread of more than 5 °C between racks is investigated.

## 4. Inspection

4.1 A visual inspection of each container is carried out monthly: doors and seals, HVAC operation, fire detection panel status, signs of leakage or swelling.

4.2 HVAC filters and the condensate drain are checked monthly.

4.3 A full capacity test is carried out every 6 months.

4.4 Thermographic inspection of DC busbars and cable terminations is carried out every 6 months.

## 5. Abnormal conditions

5.1 On a cell temperature alarm the affected rack is taken offline and the HVAC status is checked.

5.2 Any off-gas alarm is handled under SOP-BESS-01.

## 6. Safety

6.1 Opening a battery rack or DC panel requires a permit under SOP-PTW-01. Racks remain energised even when the container is disconnected from the grid.

6.2 Nobody works alone inside a BESS container. A second person remains at the door with a radio.

## 7. Changes from Revision 1

7.1 SOC window narrowed from 10–90 percent to 15–85 percent.

7.2 Cell temperature alarm lowered from 45 °C to 40 °C; trip at 50 °C added.

7.3 Cell voltage deviation alarm lowered from 50 mV to 30 mV.

7.4 Maximum continuous C-rate lowered from 1C to 0.5C.

7.5 HVAC checks changed from quarterly to monthly; capacity test and busbar thermography changed from annual to every 6 months.
