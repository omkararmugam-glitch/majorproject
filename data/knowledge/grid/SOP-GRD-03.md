---
id: SOP-GRD-03
title: Feeder Faults, Auto-Reclose and Restoration
doc_type: sop
asset_type: grid
version: "1.0"
effective_date: 2022-08-01
supersedes: null
synthetic: true
---
# SOP-GRD-03: Feeder Faults, Auto-Reclose and Restoration

> SYNTHETIC DOCUMENT. Written for GridMind AI development and testing. It is not a real operating procedure, standard or regulation. All values are illustrative.

## 1. Purpose and scope

1.1 This procedure covers the response to faults on 33 kV collector and distribution feeders, including auto-reclose and the restoration of healthy sections.

## 2. Auto-reclose

2.1 Overhead line feeders use one fast and one delayed auto-reclose shot. The first dead time is 0.5 seconds and the second dead time is 15 seconds.

2.2 Underground cable feeders do not use auto-reclose, because cable faults are almost always permanent and re-energising a cable fault causes further damage.

2.3 Mixed feeders with more than 50 percent of their length in cable have auto-reclose disabled.

2.4 If the feeder trips again after the last reclose shot, the breaker locks out.

## 3. After lockout

3.1 A feeder that has locked out must not be re-energised until either a line patrol has been completed and has found no damage, or the Control Engineer authorises a single test-close based on fault indicator information.

3.2 Only one test-close is allowed. If the test-close trips, the feeder stays de-energised until the fault is found.

3.3 Re-energising a feeder with people known to be near the line is prohibited.

## 4. Fault location and restoration

4.1 Fault passage indicators and protection relay fault-distance data are used to narrow the faulted section.

4.2 The faulted section is isolated by opening the switches either side of it, under a switching programme (SOP-GRD-01).

4.3 Healthy sections are restored from alternative supply points. The target is to restore healthy sections within 30 minutes of lockout.

4.4 Renewable plants connected to a restored section are reconnected only after the plant operator confirms that their own protection has reset.

## 5. Notification

5.1 A lockout that disconnects more than 10 MW of generation is reported as a Severity 2 incident under SOP-INC-01.

5.2 Customers with critical loads on the feeder are informed within 30 minutes.

## 6. Records

6.1 Each fault is recorded with time, protection operation, reclose result, fault location, cause and restoration time.

## 7. Human decisions

7.1 Test-closing a feeder, sectionalising and restoration switching are decided and executed by the Control Engineer and authorised field staff. Decision-support systems may propose a likely faulted section from fault indicator data but may not operate switches.

## 8. Vegetation and repeat faults

8.1 A feeder with three or more transient faults within 30 days is patrolled within 14 days, with attention to vegetation and bird activity.

8.2 Vegetation found within 3 m of a 33 kV overhead conductor is cleared within 30 days.
