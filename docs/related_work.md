# Related work: why no new model family, and why no physics-informed hybrid

This project trains three pre-registered model families (ridge, random forest, gradient boosting) and does not add a
fourth. Two published findings support that choice. They are recorded here so the reports can cite them instead of
reproducing them.

1. **Features move accuracy; architecture does not.** Tree ensembles with good features reach nRMSE 11.6 %. A
   CNN–foundation–transformer stack reaches 12.1 % on comparable data. A fourth family would spend the remaining time
   on the axis with the lowest return, and it would break the pre-registration.
   *Reference: [to be inserted by the author].*

2. **Physics-informed hybrids give no test gain.** Published work tested feature augmentation and residual learning,
   integrated more carefully than this project's physics features. It found negligible test gain and no data-efficiency
   benefit. This project cites that negative result rather than reproducing it.
   *Reference: [to be inserted by the author].*

> The two references are deliberately left as placeholders. The figures above come from the project brief, and its
> sources were not supplied with it, so no citation has been invented. Insert the bibliographic entries before this
> is cited in the paper.

The physics this project adds instead (src/physics_extended.py: clear-sky detection, a single-diode model fitted from
the record's own I–V columns, an incidence-angle modifier) is a **comparator** and a **diagnostic**. It is never a
feature of any trained model. Results: `artifacts/sites/<site_id>/physics/physics_models.md`.
