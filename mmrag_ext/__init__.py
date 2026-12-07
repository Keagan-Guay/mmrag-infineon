"""Extensions built AFTER the award (see README, section 'Extensions after the award').

The frozen award code lives in ../v1_award_version/ and is never imported from here,
except that bench code re-uses the award `MMRAGBackend._minmax_scale` formula by
re-implementing it verbatim in `scoring.minmax_scale` (a unit test pins the two together).
"""
