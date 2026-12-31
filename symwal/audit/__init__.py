"""SymWAL Layer 3 optional static-analysis and pytest verification harness."""

from __future__ import annotations

from symwal.audit.baseline import (
    _classify_runtime_noop_py_edit,
    _did_pytest_pass_at_baseline,
    _did_pytest_pass_at_baseline_detailed,
    _discover_coupled_regression_tests,
    _extract_pytest_fail_node_id,
    _find_baseline_regression_nodes,
    _find_baseline_regression_nodes_detailed,
    _find_same_file_twin_unedited_lines,
    _find_unedited_sibling_variants,
    _is_scratch_untracked_path,
    _map_test_paths_to_source_hints,
    _test_file_has_missing_external_deps,
    _tok_set_for_test_coupling,
    sweep_scratch_files,
)
from symwal.audit.class_checks import (
    _fn_local_init_profile,
    _invalid_property_arities,
    _public_class_members,
    _undefined_basefree_self_attrs,
    _zero_arg_doc_calls,
)
from symwal.audit.contracts import _check_api_and_template_contracts
from symwal.audit.jit_playbook import extract_jit_ast_playbook
from symwal.audit.symtable_checks import (
    _module_exported_names,
    _resolve_undefined_import_hint,
    _unresolved_globals_via_symtable,
    _unresolved_globals_with_scope_lines,
    _unresolved_local_module_attrs,
    _unresolved_stdlib_module_attrs,
    check_newly_introduced_undefined_names,
)

__all__ = [
    "_check_api_and_template_contracts",
    "_classify_runtime_noop_py_edit",
    "_did_pytest_pass_at_baseline",
    "_did_pytest_pass_at_baseline_detailed",
    "_discover_coupled_regression_tests",
    "_extract_pytest_fail_node_id",
    "_find_baseline_regression_nodes",
    "_find_baseline_regression_nodes_detailed",
    "_find_same_file_twin_unedited_lines",
    "_find_unedited_sibling_variants",
    "_fn_local_init_profile",
    "_invalid_property_arities",
    "_is_scratch_untracked_path",
    "_map_test_paths_to_source_hints",
    "_module_exported_names",
    "_public_class_members",
    "_resolve_undefined_import_hint",
    "_test_file_has_missing_external_deps",
    "_tok_set_for_test_coupling",
    "_undefined_basefree_self_attrs",
    "_unresolved_globals_via_symtable",
    "_unresolved_globals_with_scope_lines",
    "_unresolved_local_module_attrs",
    "_unresolved_stdlib_module_attrs",
    "_zero_arg_doc_calls",
    "check_newly_introduced_undefined_names",
    "extract_jit_ast_playbook",
    "sweep_scratch_files",
]
