"""Plots for search result analysis."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from scipy import stats


class SearchPlots:
    """Visual summaries of candidate, operation and training statistics."""

    def plot_encoder_decoder_analysis(
        self, figsize: tuple[int, int] = (12, 6)
    ) -> plt.Figure:
        """Create focused encoder/decoder/attention analysis plot"""
        fig, axes = plt.subplots(1, 3, figsize=figsize)
        fig.suptitle(
            "Encoder/Decoder/Attention Architecture Analysis",
            fontsize=16,
            fontweight="bold",
        )

        # Row 1: Component selection patterns
        self._plot_encoder_analysis(axes[0])
        self._plot_decoder_analysis(axes[1])
        self._plot_attention_analysis(axes[2])

        # Row 2: Final selections for trained models
        # self._plot_final_encoder_choices(axes[1, 0])
        # self._plot_final_decoder_choices(axes[1, 1])
        # self._plot_final_attention_choices(axes[1, 2])

        plt.tight_layout()
        return fig

    def plot_operation_analysis(
        self, figsize: tuple[int, int] = (16, 10)
    ) -> plt.Figure:
        """Create focused operation/block analysis plot with a centered plot on second row"""
        fig = plt.figure(figsize=figsize)
        fig.suptitle("Operation and Block Analysis", fontsize=16, fontweight="bold")

        # Use 2 rows, 4 columns for flexible layout
        gs = GridSpec(2, 4, figure=fig)

        # Top row: two full-width plots
        ax1 = fig.add_subplot(gs[0, 0:2])
        ax2 = fig.add_subplot(gs[0, 2:4])

        # Bottom row: centered half-width (middle 2 columns out of 4)
        ax3 = fig.add_subplot(gs[1, 1:3])

        # Fill the axes
        self._plot_operation_frequencies(ax1)
        self._plot_operation_performance_impact(ax2)
        self._plot_architecture_complexity(ax3)

        plt.tight_layout(rect=[0, 0, 1, 0.96])  # Leave space for suptitle
        return fig

    def plot_correlation_analysis(
        self, figsize: tuple[int, int] = (14, 8)
    ) -> plt.Figure:
        """Create focused correlation analysis plot"""
        fig, axes = plt.subplots(1, 2, figsize=figsize)
        fig.suptitle(
            "Architecture-Performance Correlation Analysis",
            fontsize=16,
            fontweight="bold",
        )

        # Correlation heatmap
        self._plot_correlation_heatmap(axes[0])

        # Top correlations bar chart
        self._plot_top_correlations(axes[1])

        plt.tight_layout()
        return fig

    def plot_performance_analysis(
        self, figsize: tuple[int, int] = (16, 8)
    ) -> plt.Figure:
        """Create focused performance analysis plot"""
        fig, axes = plt.subplots(1, 2, figsize=figsize)
        fig.suptitle("Performance Analysis", fontsize=16, fontweight="bold")

        # Performance distributions
        self._plot_performance_distributions(axes[0])

        # Training success analysis
        self._plot_training_success_analysis(axes[1])

        plt.tight_layout()
        return fig

    def _plot_encoder_analysis(self, ax):
        """Plot encoder selection patterns"""
        encoder_data = self.patterns["component_analysis"].get("encoder", {})

        if not encoder_data:
            ax.text(
                0.5,
                0.5,
                "No Encoder Data",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
            ax.set_title("Encoder Selection Patterns")
            return

        encoders = list(encoder_data.keys())
        overall_counts = [encoder_data[enc]["overall"] for enc in encoders]
        top_counts = [encoder_data[enc]["top_candidates"] for enc in encoders]
        trained_counts = [encoder_data[enc]["trained"] for enc in encoders]
        [encoder_data[enc]["avg_weight"] for enc in encoders]

        x = np.arange(len(encoders))
        width = 0.25

        ax.bar(
            x - width,
            overall_counts,
            width,
            label="All Candidates",
            alpha=0.8,
            color="skyblue",
        )
        ax.bar(x, top_counts, width, label="Top Candidates", alpha=0.8, color="orange")
        ax.bar(
            x + width,
            trained_counts,
            width,
            label="Trained",
            alpha=0.8,
            color="lightgreen",
        )

        # Add weight information
        # for i, (bar, weight) in enumerate(zip(bars1, avg_weights)):
        #     if weight > 0:
        #         ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
        #                f'α:{weight:.2f}', ha='center', va='bottom', fontsize=8, rotation=90)

        ax.set_title("Encoder Selection Patterns")
        ax.set_xlabel("Encoder Types")
        ax.set_ylabel("Count")
        ax.set_xticks(x)
        ax.set_xticklabels(
            [enc.replace("Encoder", "") for enc in encoders], rotation=45, ha="right"
        )
        ax.legend()
        ax.grid(True, alpha=0.3)

    def _plot_decoder_analysis(self, ax):
        """Plot decoder selection patterns"""
        decoder_data = self.patterns["component_analysis"].get("decoder", {})

        if not decoder_data:
            ax.text(
                0.5,
                0.5,
                "No Decoder Data",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
            ax.set_title("Decoder Selection Patterns")
            return

        decoders = list(decoder_data.keys())
        overall_counts = [decoder_data[dec]["overall"] for dec in decoders]
        top_counts = [decoder_data[dec]["top_candidates"] for dec in decoders]
        trained_counts = [decoder_data[dec]["trained"] for dec in decoders]
        [decoder_data[dec]["avg_weight"] for dec in decoders]

        x = np.arange(len(decoders))
        width = 0.25

        ax.bar(
            x - width,
            overall_counts,
            width,
            label="All Candidates",
            alpha=0.8,
            color="lightcoral",
        )
        ax.bar(x, top_counts, width, label="Top Candidates", alpha=0.8, color="gold")
        ax.bar(
            x + width,
            trained_counts,
            width,
            label="Trained",
            alpha=0.8,
            color="lightseagreen",
        )

        # Add weight information
        # for i, (bar, weight) in enumerate(zip(bars1, avg_weights)):
        #     if weight > 0:
        #         ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
        #                f'α:{weight:.2f}', ha='center', va='bottom', fontsize=8, rotation=90)

        ax.set_title("Decoder Selection Patterns")
        ax.set_xlabel("Decoder Types")
        ax.set_ylabel("Count")
        ax.set_xticks(x)
        ax.set_xticklabels(
            [dec.replace("Decoder", "") for dec in decoders], rotation=45, ha="right"
        )
        ax.legend()
        ax.grid(True, alpha=0.3)

    def _plot_attention_analysis(self, ax):
        """Plot attention usage analysis"""
        attention_data = self.patterns["attention_analysis"]

        if not attention_data or "attention_choices" not in attention_data:
            # Fallback to simple usage statistics
            if attention_data:
                categories = ["Uses Attention", "No Attention"]
                usage_counts = [
                    attention_data.get("overall_usage", 0),
                    len(self.analysis_df) - attention_data.get("overall_usage", 0),
                ]
                colors = ["#4ECDC4", "#FF6B6B"]
                wedges, texts, autotexts = ax.pie(
                    usage_counts,
                    labels=categories,
                    autopct="%1.1f%%",
                    colors=colors,
                    startangle=90,
                )
                for autotext in autotexts:
                    autotext.set_color("white")
                    autotext.set_fontweight("bold")
                ax.set_title("Attention Usage")
            else:
                ax.text(
                    0.5,
                    0.5,
                    "No Attention Data",
                    ha="center",
                    va="center",
                    transform=ax.transAxes,
                )
                ax.set_title("Attention Usage")
            return

        choices = attention_data["attention_choices"]
        labels = list(choices.keys())
        sizes = list(choices.values())

        colors = ["#FF6B6B", "#4ECDC4", "#45B7D1", "#96CEB4", "#FFEAA7"]
        wedges, texts, autotexts = ax.pie(
            sizes,
            labels=labels,
            autopct="%1.1f%%",
            colors=colors[: len(labels)],
            startangle=90,
        )

        for autotext in autotexts:
            autotext.set_color("white")
            autotext.set_fontweight("bold")

        ax.set_title("Attention Bridge Selection")

    def _plot_final_encoder_choices(self, ax):
        """Plot final encoder choices for trained models"""
        final_data = self.patterns["final_analysis"]

        if "final_encoders" not in final_data:
            ax.text(
                0.5,
                0.5,
                "No Final Encoder Data",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
            ax.set_title("Final Encoder Choices")
            return

        encoders = final_data["final_encoders"]
        encoder_weights = final_data.get("final_encoder_weights", {})

        encoder_names = list(encoders.keys())
        encoder_counts = list(encoders.values())
        [encoder_weights.get(name, 0) for name in encoder_names]

        ax.bar(range(len(encoder_names)), encoder_counts, alpha=0.8, color="lightblue")

        # Add weight information
        # for i, (bar, weight, name) in enumerate(zip(bars, weights, encoder_names)):
        #     ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
        #            f'{encoders[name]}\nα:{weight:.3f}',
        #            ha='center', va='bottom', fontweight='bold', fontsize=9)

        ax.set_title("Final Encoder Choices (Trained Models)")
        ax.set_xlabel("Encoder Types")
        ax.set_ylabel("Count")
        ax.set_xticks(range(len(encoder_names)))
        ax.set_xticklabels(
            [name.replace("Encoder", "") for name in encoder_names],
            rotation=45,
            ha="right",
        )
        ax.grid(True, alpha=0.3)

    def _plot_final_decoder_choices(self, ax):
        """Plot final decoder/RNN choices for trained models"""
        final_data = self.patterns["final_analysis"]

        # Prefer RNN types if available, otherwise use decoder types
        if "final_rnn_types" in final_data:
            choices = final_data["final_rnn_types"]
            title = "Final RNN Type Choices (Trained Models)"
            xlabel = "RNN Types"
        elif "final_decoders" in final_data:
            choices = final_data["final_decoders"]
            title = "Final Decoder Choices (Trained Models)"
            xlabel = "Decoder Types"
        else:
            ax.text(
                0.5,
                0.5,
                "No Final Decoder Data",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
            ax.set_title("Final Decoder/RNN Choices")
            return

        choice_names = list(choices.keys())
        choice_counts = list(choices.values())

        bars = ax.bar(
            range(len(choice_names)), choice_counts, alpha=0.8, color="lightcoral"
        )

        # Add count labels
        for bar, count in zip(bars, choice_counts):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.05,
                str(count),
                ha="center",
                va="bottom",
                fontweight="bold",
            )

        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Count")
        ax.set_xticks(range(len(choice_names)))
        ax.set_xticklabels(
            [name.replace("Decoder", "") for name in choice_names],
            rotation=45,
            ha="right",
        )
        ax.grid(True, alpha=0.3)

    def _plot_final_attention_choices(self, ax):
        """Plot final attention choices for trained models"""
        final_data = self.patterns["final_analysis"]

        if "final_attention_choices" not in final_data:
            # Show simple usage rate if available
            if "final_attention_rate" in final_data:
                rate = final_data["final_attention_rate"] * 100
                categories = ["Uses Attention", "No Attention"]
                sizes = [rate, 100 - rate]
                colors = ["#4ECDC4", "#FF6B6B"]

                wedges, texts, autotexts = ax.pie(
                    sizes,
                    labels=categories,
                    autopct="%1.1f%%",
                    colors=colors,
                    startangle=90,
                )
                for autotext in autotexts:
                    autotext.set_color("white")
                    autotext.set_fontweight("bold")
                ax.set_title("Final Attention Usage (Trained)")
            else:
                ax.text(
                    0.5,
                    0.5,
                    "No Final Attention Data",
                    ha="center",
                    va="center",
                    transform=ax.transAxes,
                )
                ax.set_title("Final Attention Choices")
            return

        choices = final_data["final_attention_choices"]
        choice_names = list(choices.keys())
        choice_counts = list(choices.values())

        colors = ["#FF6B6B", "#4ECDC4", "#45B7D1", "#96CEB4"]
        wedges, texts, autotexts = ax.pie(
            choice_counts,
            labels=choice_names,
            autopct="%1.1f%%",
            colors=colors[: len(choice_names)],
            startangle=90,
        )

        for autotext in autotexts:
            autotext.set_color("white")
            autotext.set_fontweight("bold")

        ax.set_title("Final Attention Choices (Trained)")

    def _plot_operation_frequencies(self, ax):
        """Plot operation frequency analysis"""
        op_data = self.patterns["operation_analysis"]

        operations = list(op_data["overall"].keys())
        overall_freq = [op_data["overall"][op] for op in operations]
        trained_freq = [op_data["trained_candidates"][op] for op in operations]

        x = np.arange(len(operations))
        width = 0.35

        ax.bar(
            x - width / 2,
            overall_freq,
            width,
            label="All Candidates",
            alpha=0.7,
            color="lightblue",
        )
        ax.bar(
            x + width / 2,
            trained_freq,
            width,
            label="Trained Models",
            alpha=0.7,
            color="orange",
        )

        ax.set_title("Operation Usage Frequency")
        ax.set_xlabel("Operations")
        ax.set_ylabel("Frequency")
        ax.set_xticks(x)
        ax.set_xticklabels(operations, rotation=45, ha="right")
        ax.legend()
        ax.grid(True, alpha=0.3)

    def _plot_operation_performance_impact(self, ax):
        """Plot performance impact of each operation"""
        op_columns = [col for col in self.analysis_df.columns if col.startswith("op_")]
        operations = [col.replace("op_", "") for col in op_columns]

        impacts = []
        p_values = []

        for op_col in op_columns:
            has_op = self.analysis_df[op_col] == 1
            no_op = self.analysis_df[op_col] == 0

            if len(self.analysis_df[has_op]) > 0 and len(self.analysis_df[no_op]) > 0:
                with_op_score = self.analysis_df[has_op]["zero_cost_score"].mean()
                without_op_score = self.analysis_df[no_op]["zero_cost_score"].mean()
                impact = with_op_score - without_op_score

                _, p_value = stats.ttest_ind(
                    self.analysis_df[has_op]["zero_cost_score"].dropna(),
                    self.analysis_df[no_op]["zero_cost_score"].dropna(),
                )
                impacts.append(impact)
                p_values.append(p_value)
            else:
                impacts.append(0)
                p_values.append(1.0)

        # Color bars by significance
        colors = ["red" if p < 0.05 else "lightblue" for p in p_values]

        ax.bar(range(len(operations)), impacts, color=colors, alpha=0.7)
        ax.axhline(y=0, color="black", linestyle="-", alpha=0.3)

        ax.set_title("Operation Performance Impact\n(Red = Significant, p < 0.05)")
        ax.set_xlabel("Operations")
        ax.set_ylabel("Performance Impact")
        ax.set_xticks(range(len(operations)))
        ax.set_xticklabels(operations, rotation=45, ha="right")
        ax.grid(True, alpha=0.3)

    def _plot_architecture_complexity(self, ax):
        """Plot architecture complexity analysis"""
        if "num_operations" not in self.analysis_df.columns:
            ax.text(
                0.5,
                0.5,
                "No Complexity Data",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
            ax.set_title("Architecture Complexity")
            return

        # Bin by number of operations
        complexity_bins = self.analysis_df["num_operations"].value_counts().sort_index()

        bars = ax.bar(
            complexity_bins.index, complexity_bins.values, alpha=0.7, color="lightgreen"
        )

        # Add count labels
        for bar, count in zip(bars, complexity_bins.values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.1,
                str(count),
                ha="center",
                va="bottom",
                fontweight="bold",
            )

        ax.set_title("Architecture Complexity Distribution")
        ax.set_xlabel("Number of Operations")
        ax.set_ylabel("Count")
        ax.grid(True, alpha=0.3)

    def _plot_operation_success_rates(self, ax):
        """Plot success rates (training rate) for each operation"""
        op_data = self.patterns["operation_analysis"]

        operations = list(op_data["overall"].keys())
        success_rates = []

        for op in operations:
            overall = op_data["overall"][op]
            trained = op_data["trained_candidates"][op]
            rate = trained / overall if overall > 0 else 0
            success_rates.append(rate * 100)

        bars = ax.bar(
            range(len(operations)), success_rates, alpha=0.7, color="mediumpurple"
        )

        # Add percentage labels
        for bar, rate in zip(bars, success_rates):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1,
                f"{rate:.1f}%",
                ha="center",
                va="bottom",
                fontweight="bold",
            )

        ax.set_title("Operation Training Success Rates")
        ax.set_xlabel("Operations")
        ax.set_ylabel("Success Rate (%)")
        ax.set_xticks(range(len(operations)))
        ax.set_xticklabels(operations, rotation=45, ha="right")
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, max(success_rates) * 1.1 if success_rates else 100)

    def _plot_correlation_heatmap(self, ax):
        """Plot correlation heatmap"""
        corr_df = self.analyze_correlations()

        if corr_df.empty:
            ax.text(
                0.5,
                0.5,
                "No Correlation Data",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
            return

        # Create pivot table for heatmap
        heatmap_data = corr_df.pivot(
            index="architectural_feature",
            columns="performance_metric",
            values="correlation",
        )

        # Create heatmap
        im = ax.imshow(
            heatmap_data.values,
            cmap="RdBu_r",
            aspect="auto",
            vmin=-1,
            vmax=1,
            interpolation="nearest",
        )

        # Set labels
        ax.set_xticks(range(len(heatmap_data.columns)))
        ax.set_yticks(range(len(heatmap_data.index)))
        ax.set_xticklabels(heatmap_data.columns, rotation=45, ha="right")
        ax.set_yticklabels(heatmap_data.index)

        # Add correlation values
        for i in range(len(heatmap_data.index)):
            for j in range(len(heatmap_data.columns)):
                if not pd.isna(heatmap_data.iloc[i, j]):
                    corr_val = heatmap_data.iloc[i, j]
                    text_color = "white" if abs(corr_val) > 0.6 else "black"
                    ax.text(
                        j,
                        i,
                        f"{corr_val:.2f}",
                        ha="center",
                        va="center",
                        color=text_color,
                        fontweight="bold",
                    )

        ax.set_title("Architecture-Performance Correlations")

        # Add colorbar
        cbar = plt.colorbar(im, ax=ax, shrink=0.6)
        cbar.set_label("Correlation Coefficient")

    def _plot_top_correlations(self, ax):
        """Plot top correlations as bar chart"""
        corr_df = self.analyze_correlations()

        if corr_df.empty:
            ax.text(
                0.5,
                0.5,
                "No Correlation Data",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
            ax.set_title("Top Correlations")
            return

        # Get top correlations by absolute value
        top_corr = corr_df.loc[corr_df["correlation"].abs().nlargest(10).index]

        if top_corr.empty:
            ax.text(
                0.5,
                0.5,
                "No Strong Correlations",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
            ax.set_title("Top Correlations")
            return

        # Create labels and colors
        labels = [
            (
                f"{row['architectural_feature'][:15]}..."
                if len(row["architectural_feature"]) > 15
                else row["architectural_feature"]
            )
            for _, row in top_corr.iterrows()
        ]
        correlations = top_corr["correlation"].values
        colors = ["red" if corr < 0 else "blue" for corr in correlations]

        bars = ax.barh(range(len(labels)), correlations, color=colors, alpha=0.7)

        # Add correlation values on bars
        for i, (bar, corr) in enumerate(zip(bars, correlations)):
            ax.text(
                bar.get_width() + 0.01 if corr > 0 else bar.get_width() - 0.01,
                bar.get_y() + bar.get_height() / 2,
                f"{corr:.3f}",
                ha="left" if corr > 0 else "right",
                va="center",
                fontweight="bold",
            )

        ax.set_title("Top Architecture-Performance Correlations")
        ax.set_xlabel("Correlation Coefficient")
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels)
        ax.axvline(x=0, color="black", linestyle="-", alpha=0.3)
        ax.grid(True, alpha=0.3)

    def _plot_performance_distributions(self, ax):
        """Plot performance metric distributions"""
        if "zero_cost_score" not in self.analysis_df.columns:
            ax.text(
                0.5,
                0.5,
                "No Performance Data",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
            ax.set_title("Performance Distributions")
            return

        # Plot distributions for different groups
        all_scores = self.analysis_df["zero_cost_score"].dropna()
        top_scores = self.analysis_df[self.analysis_df["is_top_candidate"]][
            "zero_cost_score"
        ].dropna()
        trained_scores = self.analysis_df[self.analysis_df["was_trained"]][
            "zero_cost_score"
        ].dropna()

        ax.hist(
            all_scores, bins=20, alpha=0.5, label="All Candidates", color="lightblue"
        )
        if not top_scores.empty:
            ax.hist(
                top_scores, bins=15, alpha=0.7, label="Top Candidates", color="orange"
            )
        if not trained_scores.empty:
            ax.hist(
                trained_scores,
                bins=10,
                alpha=0.8,
                label="Trained Models",
                color="green",
            )

        ax.set_title("Zero-Cost Score Distributions")
        ax.set_xlabel("Zero-Cost Score")
        ax.set_ylabel("Frequency")
        ax.legend()
        ax.grid(True, alpha=0.3)

    def _plot_training_success_analysis(self, ax):
        """Plot training success analysis"""
        # Calculate success rates by score quartiles
        if "zero_cost_score" not in self.analysis_df.columns:
            ax.text(
                0.5,
                0.5,
                "No Score Data",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
            ax.set_title("Training Success Analysis")
            return

        # Create quartiles
        quartiles = pd.qcut(
            self.analysis_df["zero_cost_score"], q=4, labels=False, duplicates="drop"
        )

        success_rates = []
        quartile_labels = []

        if quartiles.isna().all():
            quartiles = quartiles.fillna(0)
        for quartile in sorted(quartiles.dropna().unique()):
            mask = quartiles == quartile
            total = mask.sum()
            trained = self.analysis_df[mask]["was_trained"].sum()
            success_rate = trained / total * 100 if total > 0 else 0

            success_rates.append(success_rate)
            quartile_labels.append(f"Q{int(quartile) + 1}\n(n={total})")

        bars = ax.bar(
            range(len(quartile_labels)), success_rates, alpha=0.7, color="lightcoral"
        )

        # Add percentage labels
        for bar, rate in zip(bars, success_rates):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1,
                f"{rate:.1f}%",
                ha="center",
                va="bottom",
                fontweight="bold",
            )

        ax.set_title("Training Success Rate by Score Quartile")
        ax.set_xlabel("Score Quartiles")
        ax.set_ylabel("Training Success Rate (%)")
        ax.set_xticks(range(len(quartile_labels)))
        ax.set_xticklabels(quartile_labels)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, max(100.0, max(success_rates, default=0) * 1.2))

    def plot_architecture_space_exploration(
        self, figsize: tuple[int, int] = (14, 6)
    ) -> plt.Figure:
        """Visualize the exploration of architectural space"""
        fig, axes = plt.subplots(1, 2, figsize=figsize)

        # 1. Hidden dimension vs performance
        scatter_data = self.analysis_df.dropna(subset=["zero_cost_score"])

        scatter = axes[0].scatter(
            scatter_data["hidden_dim"],
            scatter_data["zero_cost_score"],
            c=scatter_data["num_operations"],
            s=scatter_data["num_cells"] * 50,
            alpha=0.6,
            cmap="viridis",
        )

        axes[0].set_xlabel("Hidden Dimension")
        axes[0].set_ylabel("Zero-Cost Score")
        axes[0].set_title(
            "Architecture Space Exploration\n(Size=Cells, Color=Operations)"
        )
        axes[0].grid(True, alpha=0.3)

        # Add colorbar
        cbar = plt.colorbar(scatter, ax=axes[0])
        cbar.set_label("Number of Operations")

        # Highlight top candidates
        if len(self.analysis_df[self.analysis_df["is_top_candidate"]]) > 0:
            top_data = self.analysis_df[self.analysis_df["is_top_candidate"]]
            axes[0].scatter(
                top_data["hidden_dim"],
                top_data["zero_cost_score"],
                s=100,
                facecolors="none",
                edgecolors="red",
                linewidth=2,
                label="Top Candidates",
            )
            axes[0].legend()

        # 2. Performance distribution by architecture configuration
        config_performance = {}
        for _, row in self.analysis_df.iterrows():
            config = f"{row['num_cells']}C-{row['num_nodes']}N"
            if config not in config_performance:
                config_performance[config] = []
            config_performance[config].append(row["zero_cost_score"])

        configs = list(config_performance.keys())
        scores = [config_performance[config] for config in configs]

        bp = axes[1].boxplot(scores, patch_artist=True)
        axes[1].set_xticks(range(1, len(configs) + 1), configs)

        # Color the boxes
        colors = plt.cm.Set3(np.linspace(0, 1, len(bp["boxes"])))
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)

        axes[1].set_xlabel("Architecture Configuration (Cells-Nodes)")
        axes[1].set_ylabel("Zero-Cost Score")
        axes[1].set_title("Performance Distribution by Architecture")
        axes[1].grid(True, alpha=0.3)
        axes[1].tick_params(axis="x", rotation=45)

        plt.tight_layout()
        return fig

    def plot_metric_architecture_correlations(
        self, method: str = "pearson", figsize=(16, 10)
    ) -> plt.Figure:
        """
        Plot heatmap of correlations between zero-cost metrics and architectural features.

        Args:
            method: 'pearson' or 'spearman'
        """

        df = self.analysis_df.copy()

        # Identify features and metrics
        metrics_cols = [col for col in df.columns if col.startswith("zcm_")]
        arch_cols = [
            col
            for col in df.columns
            if col in ["num_operations", "hidden_dim", "num_cells", "num_nodes"]
            or col.startswith("op_")
        ]

        if method not in ("pearson", "spearman"):
            raise ValueError("Expected pearson or spearman")
        fig, ax = plt.subplots(figsize=figsize)
        if not metrics_cols or not arch_cols:
            ax.text(0.5, 0.5, "No metric and architecture pairs available", ha="center")
            return fig
        data = df[metrics_cols + arch_cols].dropna()
        matrix = data.corr(method=method).loc[metrics_cols, arch_cols]
        image = ax.imshow(
            matrix.to_numpy(dtype=float),
            vmin=-1,
            vmax=1,
            cmap="coolwarm",
            aspect="auto",
        )
        ax.set_xticks(range(len(arch_cols)), arch_cols, rotation=45, ha="right")
        ax.set_yticks(range(len(metrics_cols)), metrics_cols)
        fig.colorbar(image, ax=ax, label=f"{method.title()} Correlation")
        for (i, j), value in np.ndenumerate(matrix.to_numpy()):
            if np.isfinite(value):
                ax.text(
                    j,
                    i,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    color="white" if abs(value) > 0.65 else "black",
                )
        ax.set_title(
            f"{method.title()} Correlation: Zero-Cost Metrics vs Architectural Features",
            fontsize=14,
        )
        plt.xticks(rotation=45, ha="right")
        plt.yticks(rotation=0)
        plt.tight_layout()
        return fig

    def plot_architecture_configurations(
        self, top_k: int = 20, figsize: tuple[int, int] = (10, 6)
    ) -> plt.Figure:
        """
        Plot the frequency of combined architecture configurations like '2C-3N-128H'.

        Args:
            top_k: Number of most frequent configurations to show
            figsize: Size of the output figure
        """
        if not all(
            col in self.analysis_df.columns
            for col in ["num_cells", "num_nodes", "hidden_dim"]
        ):
            fig, ax = plt.subplots(figsize=figsize)
            ax.text(
                0.5,
                0.5,
                "Missing columns in data",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
            ax.set_title("Architecture Configuration Frequencies")
            return fig

        frame = self.analysis_df
        configs = (
            frame.num_cells.astype(str)
            + "C-"
            + frame.num_nodes.astype(str)
            + "N-"
            + frame.hidden_dim.astype(str)
            + "H"
        )
        config_counts = configs.value_counts().head(top_k)

        # Create figure
        fig, ax = plt.subplots(figsize=figsize)
        ax.barh(
            config_counts.index,
            config_counts.values,
            color=plt.cm.Purples(np.linspace(0.9, 0.4, len(config_counts))),
        )
        ax.invert_yaxis()

        ax.set_title("Top Architecture Configurations", fontsize=14, fontweight="bold")
        ax.set_xlabel("Frequency")
        ax.set_ylabel("Architecture Config")
        ax.grid(True, axis="x", alpha=0.3)

        plt.tight_layout()
        return fig
