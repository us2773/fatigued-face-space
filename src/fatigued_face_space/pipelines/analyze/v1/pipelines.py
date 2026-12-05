from kedro.pipeline import Node, Pipeline

from fatigued_face_space.nodes.features_filter.v1.nodes import filter_selected_features

from fatigued_face_space.nodes.openface.v1.nodes import (
    select_oldest_movie,
    get_openface_from_csv_timeseries
    )
from fatigued_face_space.nodes.cleansing.v1.nodes import get_cleansed_openface_timeseries

from fatigued_face_space.nodes.features_integrate.v1.nodes import get_integrated_feature
from fatigued_face_space.nodes.peak.v4.nodes import get_peak_timeseries_madnormalize
from fatigued_face_space.nodes.peak.v2.nodes import get_peak_freq_feature
from fatigued_face_space.nodes.trend.v2.nodes import (
    get_trend_mean_feature,
    get_trend_residual_timeseries,
    get_trend_var_feature,
)

def movie_selection(**kwargs) -> Pipeline:
    return Pipeline(
        [
            Node(
                func=select_oldest_movie,
                inputs=["params:openface.input_dir",
                        "params:openface.result_dir", 
                        "params:openface.input_ext", 
                        "params:openface.result_ext"],
                outputs="movie_list",
                name="select_oldest_movie",
            ),
        ]
    )
    
def extract_all_features(**kwargs) -> Pipeline:
    return Pipeline(
        [
            Node(
                func=get_openface_from_csv_timeseries,
                inputs=["movie_list", "params:openface.temporary_dir"],
                outputs="openface_timeseries",
                name="get_openface_from_csv_timeseries"
            ),

            Node(
                func=get_cleansed_openface_timeseries,
                inputs=["openface_timeseries", "movie_list"],
                outputs="cleansed_openface_timeseries",
                name="get_cleansed_openface_timeseries"
            ),

            Node(
                func=get_trend_residual_timeseries,
                inputs=["cleansed_openface_timeseries", "movie_list", "params:trend.frac", "params:trend.it", "params:trend.delta", "params:trend.return_sorted"],
                outputs="trend_residual_timeseries",
                name="get_trend_residual_timeseries"
            ),
            Node(
                func=get_trend_mean_feature,
                inputs=["trend_residual_timeseries", "movie_list"],
                outputs="trend_mean_feature",
                name="get_trend_mean_feature"
                ),
            Node(
                func=get_trend_var_feature,
                inputs=["trend_residual_timeseries", "movie_list"],
                outputs="trend_var_feature",
                name="get_trend_var_feature"
                ),
            Node(
                func=get_peak_timeseries_madnormalize,
                inputs=["trend_residual_timeseries", "movie_list", "params:peak.mad_multiplier", "params:peak.min_prominence", "params:peak.max_width_seconds", "params:peak.min_distance_seconds", "params:peak.height_multiplier", "params:peak.rel_height"],
                outputs="peak_timeseries",
                name="get_peak_timeseries"
                ),
            Node(
                func=get_peak_freq_feature,
                inputs=["peak_timeseries","trend_residual_timeseries", "movie_list"],
                outputs="peak_freq_feature",
                name="get_peak_freq_feature"
            ),
            
            Node(
                func=get_integrated_feature,
                inputs=["trend_mean_feature","trend_var_feature", "peak_freq_feature"],
                outputs="integrated_feature",
                name="get_integrated_feature"
            ),
        ]
    )


def one_movie_report(**kwargs) -> Pipeline:
    return extract_all_features() + Pipeline(
        [
            Node(
                func=filter_selected_features,
                inputs="integrated_feature",
                outputs="filtered_integrated_feature",
                name="filter_selected_features",
            ),
        ])
