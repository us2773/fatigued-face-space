from kedro.pipeline import Node, Pipeline

from fatigued_face_space.nodes.json_response.v1.nodes import create_json_response


def create_json_response_pipeline(**kwargs) -> Pipeline:
    return Pipeline([
        Node(
            func=create_json_response,
            inputs=[
                "filtered_integrated_feature", "params:json_response.analysis_id",
                "params:json_response.expected_movie_name",
                "params:json_response.analysis_version",
                "params:json_response.parameter_set_id",
            ],
            outputs="json_response", name="create_json_response",
        ),
    ])
