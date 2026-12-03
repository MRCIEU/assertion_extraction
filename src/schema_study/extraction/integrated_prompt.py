"""Explicit inferable prompt revision; frozen schema and historical v1 stay intact."""
from schema_study.design.joint_contract import SYSTEM, SELECTION_RULE, canonical, vocabulary

PROMPT_VERSION = 'joint-inferable/2.0.0'
INSTRUCTIONS = SYSTEM.removesuffix(SELECTION_RULE) + (
    ' Classify from the supplied category definitions, target names, source text and your existing biomedical knowledge.'
    ' Frozen resource assignments and their lookup tables are not supplied; do not attempt to consult or reproduce hidden assignments.'
    ' Where a definition describes a frozen resource rule, use its biomedical meaning to choose a uniquely supported category within the applicable parent.'
    ' Use the applicable other-or-unresolved category when the available information does not distinguish an explicit child.'
    ' An operational residual is an unresolved classification, not a biological property or a claim that a resource lacks a record.'
)


def render_messages(marked_source, entity_categories, predicates):
    payload = {'entity_categories': vocabulary(entity_categories),
               'predicate_categories': vocabulary(predicates), 'source': marked_source}
    return [{'role': 'system', 'content': INSTRUCTIONS},
            {'role': 'user', 'content': canonical(payload)}]
