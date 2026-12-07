from pathlib import Path
from brachyutils import ClusterBoxOptim
from brachyutils import Config_ClusterBox, Config_Catheter_Rotation

def find_max_geometry_stats(
    config_clusterbox: Config_ClusterBox,
    list_dcm: list[Path],
    dir_out: Path,
    ):
    r"""
    ### Purpose:
    - To find the maximum number of candidate catheters that CVT can generate for
    a given patient geometry and catheter box configuration.
    
    ### Inputs:
    - `config_clusterbox`: Config_ClusterBox := The configuration for the catheter box generation
    - `list_dcm`: list[Path] := The list of paths to the DICOM directories for each patient.
    - `dir_out`: Path := The output directory for the generated candidate catheters.
    
    ### Outputs:
    - For each patient gather the following statistics in a pandas dataframe and save it to a CSV file:
        - `max_num_catheters`: int := The maximum number of candidate catheters that can be generated.
        - `max_num_dwells`: int := The maximum number of dwell positions that can be generated.
        - `volume_catheter_box`: float := The volume of the catheter box in cubic centimeters.
        - `volume_structures`: float := The volume of each structure in cubic centimeters.
    """
    pass

if __name__ == "__main__":
    list_dcm = list(Path("/home/ubuntu/YourLocalHome/Data/prostate/prostate-glen-2023").glob("*/"))
    dir_out = Path("temp_data/tg43/cat-optim")
    scenarios = {
        "perpendicular":
            Config_ClusterBox(
                num_physical_catheters=25,
                box_rotation_deg=0,
                insertion_point_spacing_mm=5,
                num_decision_planes=2,
                config_catheter_rotation=Config_Catheter_Rotation(
                        x_angle_max = 0,
                        y_angle_max = 0,
                    ),
                oar_collision_margin_mm = 4,
                segment_collision_margin_mm = 5.1,
                box_margin_mm = 3,
                generation_mode = "cvt",
                ),
        "angled-insertion":
            Config_ClusterBox(
                num_physical_catheters=25,
                box_rotation_deg=0,
                insertion_point_spacing_mm=5,
                num_decision_planes=2,
                config_catheter_rotation=Config_Catheter_Rotation(
                        x_angle_max = 10,
                        y_angle_max = 10,
                    ),
                oar_collision_margin_mm = 4,
                segment_collision_margin_mm = 5.1,
                box_margin_mm = 3,
                generation_mode = "cvt",
                ),
        "curvilinear":             
            Config_ClusterBox(
                num_physical_catheters=25,
                box_rotation_deg=0,
                insertion_point_spacing_mm=5,
                num_decision_planes=4,
                config_catheter_rotation=Config_Catheter_Rotation(
                        x_angle_max = 10,
                        y_angle_max = 10,
                    ),
                oar_collision_margin_mm = 4,
                segment_collision_margin_mm = 5.1,
                box_margin_mm = 3,
                generation_mode = "cvt",
                ),
    }
    for scenario_name, config_clusterbox in scenarios.items():
        print(f"Running scenario: {scenario_name}")
        find_max_geometry_stats(
            config_clusterbox=config_clusterbox,
            list_dcm=list_dcm,
            dir_out=dir_out / scenario_name,
        )