---
id: SOP-WND-02-R2
title: Gearbox Lubrication and Oil Condition Monitoring (Revision 2)
doc_type: sop
asset_type: wind
version: "2.0"
effective_date: 2023-10-01
supersedes: SOP-WND-02-R1
synthetic: true
---
# SOP-WND-02 Revision 2: Gearbox Lubrication and Oil Condition Monitoring

> SYNTHETIC DOCUMENT. Written for GridMind AI development and testing. It is not a real operating procedure, standard or regulation. All values are illustrative.
> STATUS: Current revision. Supersedes SOP-WND-02-R1 (2020-07-01).

## 1. Purpose and scope

1.1 This procedure covers lubrication, oil sampling, online particle monitoring and temperature monitoring of main gearboxes in the wind fleet.

1.2 Revision 2 follows two gearbox failures in 2022 that oil analysis at a 12-month interval did not detect in time.

## 2. Oil sampling

2.1 An oil sample is taken from every gearbox once every 6 months.

2.2 Samples are taken from the dedicated sampling valve while the oil is warm, within 30 minutes after the turbine has stopped.

2.3 Gearboxes fitted with an online particle counter send particle counts to SCADA every 10 minutes. A step increase of more than 30 percent in the 24-hour average particle count triggers an extra laboratory sample within 7 days.

## 3. Oil condition limits

3.1 Water content must not exceed 300 ppm.

3.2 The cleanliness target is ISO 4406 code 16/14/11. One sample worse than this target requires offline filtration within 30 days.

3.3 A viscosity change of more than 10 percent from new oil requires an oil change.

3.4 Iron content rising by more than 50 percent between samples triggers an endoscope inspection of the gearbox within 14 days.

## 4. Temperature monitoring

4.1 The gearbox high-speed shaft bearing temperature alarm is set at 75 °C.

4.2 The gearbox bearing temperature trip is set at 85 °C. A trip stops the turbine automatically through its own protection; restart requires a technician inspection.

4.3 The oil sump temperature alarm is set at 65 °C.

4.4 On an alarm the control room checks the trend over the previous 24 hours, the ambient temperature and the cooler fan status before dispatching a technician.

## 5. Oil change

5.1 Gearbox oil is changed on condition (Section 3), and in any case at least every 7 years.

5.2 The in-line filter element is changed every 6 months together with the oil sample.

## 6. Changes from Revision 1

6.1 Sampling interval changed from 12 months to 6 months.

6.2 Water content limit lowered from 500 ppm to 300 ppm; cleanliness target tightened from 17/15/12 to 16/14/11.

6.3 Bearing temperature alarm lowered from 80 °C to 75 °C and a trip at 85 °C added; oil sump alarm lowered from 70 °C to 65 °C.

6.4 Fixed 5-year oil change replaced by condition-based change with a 7-year maximum.

## 7. Records

7.1 Oil analysis results are stored per gearbox serial number so that trends survive gearbox swaps between turbines.
