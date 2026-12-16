# Meeting notes with Dr. Kerby

## Consultation date

December 4, 2026.

## Feedback

- Dr. Kerby supported the dataset, research questions, and sideline decision-support Streamlit concept.
- He recommended Jake Rhodes's RF-PHATE to visualize the proximity of fourth-down situations as learned by a forest trained on the three historical decisions. Examine where choices are consistent and where they overlap in similar situations.
- Investigate the drop in go-for-it rates from fourth-and-one to fourth-and-two alongside the smaller observed difference in conversion rates. Explore expected EPA as a possible explanation and compare decisions by field position, score differential, season, and score-by-time interactions.
- EPA is a defensible objective. Expected win probability may matter more late in close games. Some score and time combinations leave few realistic options.
- Read all four pages of the project description and be able to explain and validate the methodological choices.

## Decisions

Keep temporal validation. Use RF-PHATE as supervised exploration and describe the role of decision labels in any interpretation. Start with the crosswalk and modeling-ready dataset. Build action-value estimates only where the data support comparison.

## Follow-up

See the [revised implementation plan](implementation-plan.md).
