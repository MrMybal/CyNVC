// Single source of truth for CyNVC compute programs compiled to SPIR-V 1.6.
// Format: CYNVC_PROGRAM(name, source_file, entry_point, profile, capabilities, defines)

CYNVC_PROGRAM(build_dispatch,         "build_dispatch.slang",         "buildDispatchMain",        "spirv_1_6", "", "")
CYNVC_PROGRAM(prepare_queries,        "prepare_queries.slang",        "prepareQueriesMain",       "spirv_1_6", "", "")
CYNVC_PROGRAM(postprocess_logits,     "postprocess_logits.slang",     "postprocessLogitsMain",    "spirv_1_6", "", "")
CYNVC_PROGRAM(prepare_train_samples,  "prepare_train_samples.slang",  "prepareTrainSamplesMain",  "spirv_1_6", "", "")
CYNVC_PROGRAM(compute_bce_grad,       "compute_bce_grad.slang",       "computeBceGradMain",       "spirv_1_6", "", "")
CYNVC_PROGRAM(record_train_samples,   "record_train_samples.slang",   "recordTrainSamplesMain",   "spirv_1_6", "", "")
