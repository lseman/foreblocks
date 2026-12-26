from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import stats

from .search_plots import SearchPlots


class StreamlinedDARTSAnalyzer(SearchPlots):
    """
    Streamlined statistical analyzer for DARTS multi-fidelity search results.
    Provides comprehensive analysis with minimal code repetition.
    """

    def __init__(self, search_results: dict[str, Any]):
        """Initialize analyzer with search results from DARTSTrainer.multi_fidelity_search()"""
        self.search_results = search_results
        self.candidates = search_results.get("candidates", [])
        self.top_candidates = search_results.get("top_candidates", [])
        self.trained_candidates = search_results.get("trained_candidates", [])
        self.best_candidate = search_results.get("best_candidate", {})

        self._operations = sorted(
            {
                op
                for c in self.candidates
                if c.get("success")
                for op in c.get("selected_ops", [])
            }
        )
        self._top_ids = {c["candidate_id"] for c in self.top_candidates}
        self._trained_by_id = {
            t["candidate"]["candidate_id"]: t for t in self.trained_candidates
        }
        # Core data structures
        self.analysis_df = self._create_analysis_dataframe()
        self.patterns = self._analyze_all_patterns()

    def _create_analysis_dataframe(self) -> pd.DataFrame:
        """Create comprehensive dataframe with all architectural information"""
        rows = [
            self._extract_candidate_features(c)
            for c in self.candidates
            if c.get("success")
        ]
        if not rows:
            raise ValueError("Analysis requires at least one successful candidate")
        return pd.DataFrame(rows)

    def _extract_candidate_features(self, candidate: dict) -> dict:
        """Extract all features from a single candidate"""
        row = {
            # Basic info
            "candidate_id": candidate["candidate_id"],
            "zero_cost_score": candidate["score"],
            "num_operations": len(candidate.get("selected_ops", [])),
            "hidden_dim": candidate.get("hidden_dim", 0),
            "num_cells": candidate.get("num_cells", 0),
            "num_nodes": candidate.get("num_nodes", 0),
        }

        # Add zero-cost metrics
        self._add_zcm_features(candidate, row)

        # Add operation features
        self._add_operation_features(candidate, row)

        # Add encoder/decoder features
        self._add_encoder_decoder_features(candidate, row)

        # Add training status
        self._add_training_status(candidate, row)

        return row

    def _add_zcm_features(self, candidate: dict, row: dict):
        """Add zero-cost metrics to row"""
        metrics = candidate.get("metrics") or {}
        for group in (metrics, metrics.get("metrics")):
            if isinstance(group, dict):
                for name, value in group.items():
                    if isinstance(value, (int, float, np.number)):
                        row[f"zcm_{name}"] = value

    def _add_operation_features(self, candidate, row):
        selected = set(candidate.get("selected_ops", []))
        for op in self._operations:
            row[f"op_{op}"] = int(op in selected)

    def _add_encoder_decoder_features(self, candidate: dict, row: dict):
        """Add encoder/decoder features to row"""
        model = candidate.get("model")
        if model is None:
            return

        # Extract encoder info

        self._extract_component_info(model, "forecast_encoder", "encoder", row)

        # Extract decoder info
        self._extract_component_info(model, "forecast_decoder", "decoder", row)

        # Extract attention info
        self._extract_attention_info(model, row)

    def _extract_component_info(
        self, model, component_attr: str, component_type: str, row: dict
    ):
        """Generic method to extract encoder or decoder information"""
        component = getattr(model, component_attr, None)
        if component is None:
            return
        component_name = getattr(component, "rnn_type", type(component).__name__)
        row[f"available_{component_type}s"] = str(component_name)
        row[f"num_{component_type}_types"] = 1
        row[f"likely_{component_type}"] = str(component_name)
        row[f"likely_{component_type}_weight"] = 1.0
        row[f"has_{str(component_name).lower()}_{component_type}"] = 1
        row[f"{str(component_name).lower()}_{component_type}_weight"] = 1.0
        if component_type == "decoder":
            row["rnn_names"] = str(component_name)
            row[f"{str(component_name).lower()}_rnn_weight"] = 1.0
            row["likely_rnn_type"] = str(component_name)
            row["likely_rnn_weight"] = 1.0

    def _extract_attention_info(self, model, row: dict):
        """Extract attention mechanism information"""
        try:
            decoder = getattr(model, "forecast_decoder", None)
            transformer = (
                getattr(decoder, "transformer", None) if decoder is not None else None
            )
            if transformer is None and decoder is not None:
                transformer = getattr(decoder, "rnn", None)
            layers = (
                getattr(transformer, "layers", None)
                if transformer is not None
                else None
            )
            first_layer = layers[0] if layers else None
            cross_attn = None
            if isinstance(first_layer, dict) or hasattr(first_layer, "get"):
                cross_attn = first_layer.get("cross_attn")
            elif hasattr(first_layer, "__contains__") and "cross_attn" in first_layer:
                cross_attn = first_layer["cross_attn"]
            attention_alphas = getattr(cross_attn, "attn_alphas", None)
            attention_mode = getattr(cross_attn, "attention_type", None)
            if decoder is None or (
                attention_alphas is None and not isinstance(attention_mode, str)
            ):
                row["uses_attention"] = 0
                return

            attention_modes = tuple(getattr(cross_attn, "MODES", ()))
            if attention_alphas is not None:
                attention_weights = F.softmax(attention_alphas, dim=-1)
                max_attention_idx = attention_weights.argmax().item()
            else:
                resolved = str(attention_mode).lower()
                max_attention_idx = (
                    attention_modes.index(resolved)
                    if resolved in attention_modes
                    else -1
                )
                attention_weights = torch.zeros(
                    len(attention_modes), device=next(cross_attn.parameters()).device
                )
                if max_attention_idx >= 0:
                    attention_weights[max_attention_idx] = 1.0
            row["has_attention_alphas"] = 1
            row["num_attention_options"] = len(attention_weights)

            selected_mode = (
                str(attention_modes[max_attention_idx])
                if 0 <= max_attention_idx < len(attention_modes)
                else f"attention_layer_{max_attention_idx}"
            )
            if selected_mode == "none":
                row["likely_attention"] = "no_attention"
                row["uses_attention"] = 0
            else:
                row["likely_attention"] = selected_mode
                row["uses_attention"] = 1

            row["attention_weight"] = attention_weights[max_attention_idx].item()

            row["num_attention_bridges"] = 1

        except Exception as e:
            row["attention_extraction_error"] = str(e)

    def _add_training_status(self, candidate: dict, row: dict):
        """Add training status and results"""
        candidate_id = candidate["candidate_id"]
        row["is_top_candidate"] = candidate_id in self._top_ids
        trained_info = self._trained_by_id.get(candidate_id)
        if trained_info:
            row["was_trained"] = True
            row["val_loss"] = trained_info["val_loss"]
            row["is_best"] = trained_info == self.best_candidate
            self._add_final_architecture_info(trained_info, row)
        else:
            row["was_trained"] = False
            row["val_loss"] = np.nan
            row["is_best"] = False

    def _add_final_architecture_info(self, trained_info: dict, row: dict):
        """Add final architecture choices from trained models"""
        try:
            search_results = trained_info.get("search_results", {})
            model = (
                search_results.get("model")
                if search_results
                else trained_info.get("model")
            )

            if model is None:
                return

            # Final encoder choice
            self._extract_final_component_choice(
                model, "forecast_encoder", "encoder", row
            )

            # Final decoder choice
            self._extract_final_component_choice(
                model, "forecast_decoder", "decoder", row
            )

            # Final attention choice
            self._extract_final_attention_choice(model, row)

        except Exception as e:
            row["final_arch_extraction_error"] = str(e)

    def _extract_final_component_choice(
        self, model, component_attr: str, component_type: str, row: dict
    ):
        """Extract final component choice from trained model"""
        component = getattr(model, component_attr, None)
        if component is None:
            return
        selected_component = str(
            getattr(component, "rnn_type", type(component).__name__)
        )
        row[f"final_{component_type}"] = selected_component
        row[f"final_{component_type}_weight"] = 1.0
        row[f"final_{component_type}_clean"] = selected_component
        if component_type == "decoder":
            row["final_rnn_type"] = selected_component

    def _extract_final_attention_choice(self, model, row: dict):
        """Extract final attention choice from trained model"""
        decoder = getattr(model, "forecast_decoder", None)
        transformer = (
            getattr(decoder, "transformer", None) if decoder is not None else None
        )
        if transformer is None and decoder is not None:
            transformer = getattr(decoder, "rnn", None)
        layers = (
            getattr(transformer, "layers", None) if transformer is not None else None
        )
        first_layer = layers[0] if layers else None
        cross_attn = None
        if isinstance(first_layer, dict) or hasattr(first_layer, "get"):
            cross_attn = first_layer.get("cross_attn")
        elif hasattr(first_layer, "__contains__") and "cross_attn" in first_layer:
            cross_attn = first_layer["cross_attn"]
        attention_alphas = getattr(cross_attn, "attn_alphas", None)
        attention_mode = getattr(cross_attn, "attention_type", None)
        if decoder is None or (
            attention_alphas is None and not isinstance(attention_mode, str)
        ):
            return

        attention_modes = tuple(getattr(cross_attn, "MODES", ()))
        if attention_alphas is not None:
            attention_weights = F.softmax(attention_alphas, dim=-1)
            selected_idx = attention_weights.argmax().item()
        else:
            resolved = str(attention_mode).lower()
            selected_idx = (
                attention_modes.index(resolved) if resolved in attention_modes else -1
            )
            attention_weights = torch.zeros(
                len(attention_modes), device=next(cross_attn.parameters()).device
            )
            if selected_idx >= 0:
                attention_weights[selected_idx] = 1.0

        row["final_attention_idx"] = selected_idx
        row["final_attention_weight"] = (
            attention_weights[selected_idx].item() if selected_idx >= 0 else 0.0
        )

        selected_mode = (
            str(attention_modes[selected_idx])
            if 0 <= selected_idx < len(attention_modes)
            else f"attention_layer_{selected_idx}"
        )
        if selected_mode == "none":
            row["final_attention_choice"] = "no_attention"
            row["final_uses_attention"] = 0
        else:
            row["final_attention_choice"] = selected_mode
            row["final_uses_attention"] = 1

    def _analyze_all_patterns(self) -> dict[str, Any]:
        """Analyze all architectural patterns in one pass"""
        patterns = {
            "component_analysis": {},
            "attention_analysis": {},
            "final_analysis": {},
            "operation_analysis": {},
        }

        # Analyze components (encoders, decoders, RNNs)
        component_types = ["encoder", "decoder", "rnn_type"]
        for comp_type in component_types:
            patterns["component_analysis"][comp_type] = (
                self._analyze_component_patterns(comp_type)
            )

        # Analyze attention
        patterns["attention_analysis"] = self._analyze_attention_patterns()

        # Analyze final choices for trained models
        patterns["final_analysis"] = self._analyze_final_patterns()

        # Analyze operations
        patterns["operation_analysis"] = self._analyze_operation_patterns()

        return patterns

    def _analyze_component_patterns(self, component_type: str) -> dict[str, Any]:
        """Generic method to analyze any component type patterns"""
        likely_col = f"likely_{component_type}"
        weight_col = f"likely_{component_type}_weight"

        if likely_col not in self.analysis_df.columns:
            return {}

        # Get unique component types
        component_values = set(self.analysis_df[likely_col].dropna())

        freq_data = {}
        for comp_value in component_values:
            mask = self.analysis_df[likely_col] == comp_value
            freq_data[comp_value] = {
                "overall": mask.sum(),
                "top_candidates": (mask & self.analysis_df["is_top_candidate"]).sum(),
                "trained": (mask & self.analysis_df["was_trained"]).sum(),
                "avg_weight": (
                    self.analysis_df[mask][weight_col].mean()
                    if weight_col in self.analysis_df.columns and mask.sum() > 0
                    else 0
                ),
            }

        return freq_data

    def _analyze_attention_patterns(self) -> dict[str, Any]:
        """Analyze attention usage patterns"""
        if "uses_attention" not in self.analysis_df.columns:
            return {}

        attention_stats = {
            "overall_usage": self.analysis_df["uses_attention"].sum(),
            "usage_rate": self.analysis_df["uses_attention"].mean(),
            "top_candidates_usage": self.analysis_df[
                self.analysis_df["is_top_candidate"]
            ]["uses_attention"].sum(),
            "trained_usage": self.analysis_df[self.analysis_df["was_trained"]][
                "uses_attention"
            ].sum(),
        }

        if "likely_attention" in self.analysis_df.columns:
            attention_choices = (
                self.analysis_df["likely_attention"].value_counts().to_dict()
            )
            attention_stats["attention_choices"] = attention_choices

        return attention_stats

    def _analyze_final_patterns(self) -> dict[str, Any]:
        """Analyze final architecture patterns for trained models"""
        trained_df = self.analysis_df[self.analysis_df["was_trained"]]
        if trained_df.empty:
            return {}

        final_analysis = {}

        # Analyze final components
        final_components = ["final_encoder", "final_decoder", "final_rnn_type"]
        for comp in final_components:
            if comp in trained_df.columns:
                final_analysis[f"{comp}s"] = trained_df[comp].value_counts().to_dict()

                # Add weight information
                weight_col = f"{comp}_weight"
                if weight_col in trained_df.columns:
                    weights = {}
                    for comp_value in final_analysis[f"{comp}s"]:
                        if pd.notna(comp_value):
                            mask = trained_df[comp] == comp_value
                            weights[comp_value] = trained_df[mask][weight_col].mean()
                    final_analysis[f"{comp}_weights"] = weights

        # Analyze final attention
        if "final_uses_attention" in trained_df.columns:
            final_analysis["final_attention_usage"] = trained_df[
                "final_uses_attention"
            ].sum()
            final_analysis["final_attention_rate"] = trained_df[
                "final_uses_attention"
            ].mean()

            if "final_attention_choice" in trained_df.columns:
                final_analysis["final_attention_choices"] = (
                    trained_df["final_attention_choice"].value_counts().to_dict()
                )

        return final_analysis

    def _analyze_operation_patterns(self) -> dict[str, Any]:
        """Analyze operation frequency patterns"""
        op_columns = [col for col in self.analysis_df.columns if col.startswith("op_")]
        operation_names = [col.replace("op_", "") for col in op_columns]

        patterns = {
            "overall": {},
            "top_candidates": {},
            "trained_candidates": {},
            "total_candidates": len(self.analysis_df),
            "total_top": len(self.analysis_df[self.analysis_df["is_top_candidate"]]),
            "total_trained": len(self.analysis_df[self.analysis_df["was_trained"]]),
        }

        # Calculate frequencies for each category
        for category in ["overall", "top_candidates", "trained_candidates"]:
            if category == "overall":
                df_subset = self.analysis_df
            elif category == "top_candidates":
                df_subset = self.analysis_df[self.analysis_df["is_top_candidate"]]
            else:  # trained_candidates
                df_subset = self.analysis_df[self.analysis_df["was_trained"]]

            for op_col, op_name in zip(op_columns, operation_names):
                patterns[category][op_name] = df_subset[op_col].sum()

        return patterns

    def analyze_correlations(self) -> pd.DataFrame:
        """Analyze correlations between architectural features and performance"""
        numeric_cols = self.analysis_df.select_dtypes(include=[np.number]).columns

        # Define feature groups
        arch_features = ["num_operations", "hidden_dim", "num_cells", "num_nodes"] + [
            col
            for col in numeric_cols
            if not col.startswith("zcm_")
            and (
                col.startswith("op_")
                or any(prefix in col for prefix in ("encoder", "decoder", "attention"))
            )
        ]

        performance_metrics = ["zero_cost_score"] + [
            col for col in numeric_cols if col.startswith("zcm_")
        ]

        if "val_loss" in numeric_cols and not self.analysis_df["val_loss"].isna().all():
            performance_metrics.append("val_loss")

        # Compute correlations
        corr_data = []
        for arch_feat in arch_features:
            for perf_metric in performance_metrics:
                if (
                    arch_feat in self.analysis_df.columns
                    and perf_metric in self.analysis_df.columns
                ):
                    clean_data = self.analysis_df[[arch_feat, perf_metric]].dropna()
                    if len(clean_data) > 1 and clean_data.nunique().min() > 1:
                        corr, p_value = stats.pearsonr(
                            clean_data[arch_feat], clean_data[perf_metric]
                        )
                        corr_data.append(
                            {
                                "architectural_feature": arch_feat,
                                "performance_metric": perf_metric,
                                "correlation": corr,
                                "p_value": p_value,
                                "significant": p_value < 0.05,
                                "sample_size": len(clean_data),
                            }
                        )

        return pd.DataFrame(
            corr_data,
            columns=[
                "architectural_feature",
                "performance_metric",
                "correlation",
                "p_value",
                "significant",
                "sample_size",
            ],
        )

    def generate_insights_report(self) -> str:
        """Generate comprehensive insights report"""
        report = []
        report.append("=" * 80)
        report.append("STREAMLINED DARTS ANALYSIS REPORT")
        report.append("=" * 80)

        # Overview
        report.append("\n📊 SEARCH OVERVIEW")
        report.append(f"Total candidates: {len(self.candidates)}")
        report.append(f"Top candidates: {len(self.top_candidates)}")
        report.append(f"Trained models: {len(self.trained_candidates)}")

        # Component analysis
        component_data = self.patterns["component_analysis"]
        if component_data:
            report.append("\n🏗️ COMPONENT ANALYSIS")
            for comp_type, data in component_data.items():
                if data:
                    report.append(f"  {comp_type.title()} Usage:")
                    for comp_name, freq_data in data.items():
                        clean_name = comp_name.replace("Encoder", "").replace(
                            "Decoder", ""
                        )
                        avg_weight = freq_data.get("avg_weight", 0)
                        report.append(
                            f"    {clean_name}: {freq_data['trained']} trained "
                            f"(α={avg_weight:.3f})"
                        )

        # Final selections
        final_data = self.patterns["final_analysis"]
        if final_data:
            report.append("\n🎯 FINAL SELECTIONS")
            for key, value in final_data.items():
                if isinstance(value, dict) and not key.endswith("_weights"):
                    component_type = key.replace("final_", "").replace("s", "")
                    report.append(f"  {component_type.title()}:")
                    for comp, count in value.items():
                        report.append(f"    {comp}: {count} models")

        # Strong correlations
        corr_df = self.analyze_correlations()
        strong_corr = corr_df[abs(corr_df["correlation"]) > 0.3]

        if not strong_corr.empty:
            report.append("\n🔗 STRONG CORRELATIONS (|r| > 0.3)")
            for _, row in strong_corr.head(5).iterrows():
                sig = "*" if row["p_value"] < 0.05 else ""
                report.append(
                    f"  {row['architectural_feature']} ↔ {row['performance_metric']}: "
                    f"r={row['correlation']:.3f}{sig}"
                )

        # Key insights
        report.append("\n💡 KEY INSIGHTS")

        # Best performing components
        if component_data:
            for comp_type, data in component_data.items():
                if data:
                    best_comp = max(
                        data.items(),
                        key=lambda x: x[1]["trained"] / max(x[1]["overall"], 1),
                    )
                    success_rate = best_comp[1]["trained"] / max(
                        best_comp[1]["overall"], 1
                    )
                    clean_name = (
                        best_comp[0].replace("Encoder", "").replace("Decoder", "")
                    )
                    report.append(
                        f"  • Best {comp_type}: {clean_name} "
                        f"({success_rate:.1%} success rate)"
                    )

        # Attention usage insight
        attention_data = self.patterns["attention_analysis"]
        if attention_data:
            usage_rate = attention_data.get("usage_rate", 0)
            if usage_rate > 0.5:
                report.append(
                    f"  • High attention usage ({usage_rate:.1%}) suggests complex dependencies"
                )
            else:
                report.append(
                    f"  • Low attention usage ({usage_rate:.1%}) indicates simpler patterns work well"
                )

        report.append("\n" + "=" * 80)
        return "\n".join(report)


def analyze_darts_search(
    search_results: dict[str, Any], save_plots: bool = True, plot_dir: str = "./plots/"
) -> StreamlinedDARTSAnalyzer:
    """
    Streamlined analysis of DARTS search results with focused plots.

    Args:
        search_results: Results from DARTSTrainer.multi_fidelity_search()
        save_plots: Whether to save plots to files
        plot_dir: Directory to save plots

    Returns:
        StreamlinedDARTSAnalyzer instance with all analysis results
    """
    import os

    if save_plots:
        os.makedirs(plot_dir, exist_ok=True)

    # Initialize analyzer
    analyzer = StreamlinedDARTSAnalyzer(search_results)

    print("🔍 Analyzing DARTS search results...")

    plots = {
        "encoder_decoder_analysis": analyzer.plot_encoder_decoder_analysis,
        "operation_analysis": analyzer.plot_operation_analysis,
        "performance_analysis": analyzer.plot_performance_analysis,
        "architecture_space_exploration": analyzer.plot_architecture_space_exploration,
        "metric_architecture_correlations": analyzer.plot_metric_architecture_correlations,
        "architecture_configurations": analyzer.plot_architecture_configurations,
    }
    for name, draw in plots.items():
        figure = draw()
        if save_plots:
            try:
                figure.savefig(f"{plot_dir}/{name}.png", dpi=300, bbox_inches="tight")
            finally:
                plt.close(figure)
    if save_plots:
        # Save analysis data
        analyzer.analysis_df.to_csv(f"{plot_dir}/analysis_data.csv", index=False)

        # Save correlation analysis
        corr_df = analyzer.analyze_correlations()
        if not corr_df.empty:
            corr_df.to_csv(f"{plot_dir}/correlations.csv", index=False)

        # Save patterns data
        import json

        with open(f"{plot_dir}/analysis_patterns.json", "w") as f:
            # Convert numpy values to regular Python types for JSON serialization
            def convert_numpy(obj):
                if isinstance(obj, np.ndarray):
                    return obj.tolist()
                elif isinstance(obj, np.integer):
                    return int(obj)
                elif isinstance(obj, np.floating):
                    return float(obj)
                elif isinstance(obj, dict):
                    return {k: convert_numpy(v) for k, v in obj.items()}
                elif isinstance(obj, list):
                    return [convert_numpy(item) for item in obj]
                return obj

            json.dump(convert_numpy(analyzer.patterns), f, indent=2)

    # Generate and display insights report
    print("📝 Generating insights report...")
    report = analyzer.generate_insights_report()
    print(report)

    if save_plots:
        with open(f"{plot_dir}/insights_report.txt", "w") as f:
            f.write(report)
        print(f"\n💾 All analysis saved to {plot_dir}/")
    else:
        plt.show()

    return analyzer


analyze_enhanced_darts_search = analyze_darts_search
