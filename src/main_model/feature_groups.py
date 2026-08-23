# src/main_model/feature_groups.py
#
# AUDIT NOTE: Content unchanged from the uploaded file. This is the broader
# feature universe (used for documentation/reference), not the exact channel
# list actually consumed by the tensor builder -- that list is defined
# separately inside build_temporal_tensor_dataset.py (STATIC_SCALAR/
# STATIC_MULTI/MOVEMENT_SCALAR/MOVEMENT_MULTI/PHRASE_FLAT) per your
# clarification in section 6 of the master prompt. Do not use this file's
# STATIC_FEATURES/MOVEMENT_FEATURES/PHRASE_FEATURES lists to infer actual
# tensor channel counts -- e.g. STATIC_FEATURES includes "tonic", which is
# NOT one of the 13 static tensor channels.

STATIC_FEATURES = [
    "pitch",
    "velocity",
    "energy",
    "harmonic",
    "tonic",
]

MOVEMENT_FEATURES = [
    "delta_pitch",
    "abs_delta_pitch",
    "acceleration",
    "direction",
    "curvature",

    "local_slope",
    "local_slope_variance",

    "oscillation_rate",
    "oscillation_amplitude",

    "pitch_movement_energy",

    "gamaka_intensity",
    "melodic_motion_smoothness",

    "windowed_movement_stats",

    # Temporarily disabled unstable/noisy features
    "turning_point",
    "turning_point_density",
    "sustain_duration",
    "transition_density",
    "ascending_ratio",
    "descending_ratio",
    "stable_note_ratio",
    "contour_complexity",
    "local_contour_entropy",
    "zcr_derivative",
    "peak_trough_prominence",
]

PHRASE_FEATURES = [
    "transition_probability_matrix",
    "ngram_counts",
    "contour_segment_embeddings",
    "quantized_pitch_transition",
    "tonic_relative_pitch_bin",
]

HYBRID_FEATURES = STATIC_FEATURES + MOVEMENT_FEATURES + PHRASE_FEATURES

# Expected shapes for validation
FEATURE_SHAPES = {
    # (T,) scalar features
    "pitch": ("T",),
    "velocity": ("T",),
    "energy": ("T",),
    "tonic": (),
    "delta_pitch": ("T",),
    "abs_delta_pitch": ("T",),
    "acceleration": ("T",),
    "direction": ("T",),
    "curvature": ("T",),
    "turning_point": ("T",),
    "local_slope": ("T",),
    "local_slope_variance": ("T",),
    "turning_point_density": ("T",),
    "oscillation_rate": ("T",),
    "oscillation_amplitude": ("T",),
    "sustain_duration": ("T",),
    "transition_density": ("T",),
    "pitch_movement_energy": ("T",),
    "ascending_ratio": ("T",),
    "descending_ratio": ("T",),
    "stable_note_ratio": ("T",),
    "contour_complexity": ("T",),
    "local_contour_entropy": ("T",),
    "gamaka_intensity": ("T",),
    "melodic_motion_smoothness": ("T",),
    "zcr_derivative": ("T",),
    "peak_trough_prominence": ("T",),
    "quantized_pitch_transition": ("T",),
    "tonic_relative_pitch_bin": ("T",),
    # (T, D) features
    "harmonic": ("T", 10),
    "windowed_movement_stats": ("T", 5),
    # fixed-length flat features
    "transition_probability_matrix": (144,),
    "ngram_counts": (27,),
    # variable N_segments
    "contour_segment_embeddings": ("N", 50),
}
