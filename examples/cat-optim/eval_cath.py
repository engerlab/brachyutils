from pathlib import Path
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from tqdm import tqdm
from brachyutils import load_dicom_to_plan
from brachyutils import ClusterBoxOptim
from brachyutils import Config_ClusterBox, Config_Catheter_Rotation, Optimization_Config
from brachyutils.planning.optimization.optim_cath.dosimetric_gurobi import get_optimization_result_stats
from brachyutils.planning.optimization.optim_cath.cluster_box_optim import run_sequential_catheter_optimization
from brachyutils.planning.optimization.optim_cath.config_moo import Config_MOO

def find_max_geometry_stats(
    scenarios: dict,
    list_dcm: list[Path],
    target_dose: float,
    dvh_metric_goals: dict,
    optimization_config_list: list[Optimization_Config],
    dir_out: Path,
    ):
    r"""
    ### Purpose:
    - To find the maximum number of candidate catheters that CVT can generate for
    a given patient geometry and catheter box configuration.
    
    ### Inputs:
    - `scenarios`: Dict[str, Config_ClusterBox]:= The dictionary containing cluster box scenarios to 
    for each catheter box generation.
    - `list_dcm`: list[Path] := The list of paths to the DICOM directories for each patient.
    - `dir_out`: Path := The output directory for the generated candidate catheters.
    - `dvh_metric_goals`: dict := The DVH metric goals for the optimization.
    - `optimization_config_list`: list[Optimization_Config] := The list of optimization configurations for each structure.

    ### Outputs:
    - For each patient gather the following statistics in a pandas dataframe and save it to a CSV file:
        - `max_num_catheters`: int := The maximum number of candidate catheters that can be generated.
        - `max_num_dwells`: int := The maximum number of dwell positions that can be generated.
        - `volume_structures`: float := The volume of each structure in cubic centimeters.
        - `time_dose_generation`: float := The time taken to generate the dose rate maps for the catheter box.
        - `time_build_cluster`: float := The time taken to build the cluster box.
        - `time_optimization_setup`: float := The time taken to set up the optimization problem.
        - `time_geometric_constraint`: float := The time taken to set up the geometric constraints.
        maybe for later:
        - `time_optimization_setup`: float := The time taken to set up the optimization problem.
        - `solve_time`: float := The time taken to solve the optimization problem.
        - `time_weight_tuning`: float := The time taken to tune the penalty weights for the optimization problem.
    """
    stats_list = []
    for scenario_name, config_cluster_box in scenarios.items():
        scenario_stats_list = []
        for dcm_dir in tqdm(
            list_dcm,
            desc=f"Processing {len(list_dcm)} patients for {scenario_name}",
            unit="patient",
        ):
            # XXX for debugging {
            # if "p10_body" not in dcm_dir.name:
            #     continue
            # }

            print(f"Processing patient: {dcm_dir.name}")
            clusterbox_optim = _load_dicom_to_cluster_box_optim(
                dir_dcm=dcm_dir,
                target_dose=target_dose,
                dvh_metric_goals=dvh_metric_goals,
                optimization_config_list=optimization_config_list,
                config_cluster_box=config_cluster_box,
            )
            # todo make sure the physical catheter table works with zero dwell times.
            physical_catheter_table = clusterbox_optim.get_physical_catheter_table()
            optimization_stats = get_optimization_result_stats(clusterbox_optim.optimization_object)
            stats = pd.Series({
                "scenario": scenario_name,
                "patient_id": dcm_dir.name,
                "generation_mode": config_cluster_box.generation_mode,
                "max_num_catheters": physical_catheter_table.num_catheters,
                "max_num_dwells": physical_catheter_table.num_dwell_positions,
                **clusterbox_optim.plan.get_structure_volumes(),
                **clusterbox_optim.timing_dict,
                **optimization_stats["num_voxels_optimized"],
            })
            stats_list.append(stats)
            clusterbox_optim.export_to(
                out_dir=dir_out / scenario_name / dcm_dir.name,
            )
            scenario_stats_list.append(stats)
            # break

        scenario_dir = dir_out / scenario_name
        scenario_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(scenario_stats_list).to_csv(
            scenario_dir / "max_geometry_stats.csv",
            index=False,
        )

    pd.DataFrame(stats_list).to_csv(
        dir_out / "max_geometry_stats.csv",
        index=False,
    )

def _load_dicom_to_cluster_box_optim(
    dir_dcm: Path,
    target_dose: float,
    dvh_metric_goals: dict,
    optimization_config_list: list[Optimization_Config],
    config_cluster_box: Config_ClusterBox,
    ):
    plan = load_dicom_to_plan(
        dir_dicom=dir_dcm,
        load_dicom_catheter_table=True,
        load_dicom_prescription_dose=False,
        prescription_dose=target_dose,
        dvh_metric_goals=dvh_metric_goals,
        strict_name_match=False,
        from_delivered_dwellpositions=True,
    )
    mean_catheter_angle, _ = plan.catheter_table.get_mean_catheter_angle()
    config_cluster_box.box_rotation_deg = mean_catheter_angle
    plan.catheter_table = None  # remove the original catheter table to avoid confusion
    cbox_optim = ClusterBoxOptim(
        plan=plan,
        config_cluster_box=config_cluster_box,
        optimization_config_list=optimization_config_list,
        strict_name_match=False,
    )
    return cbox_optim

def analyze_geometry_stats(
    dir_out: Path,
    list_scenario_names: list[str],
    stats_file_name: str = "max_geometry_stats.csv"):
    r"""
    ### Purpose:
    - To analyze the geometry statistics from the output directory of the catheter optimization setup.
    we get the following:
    - data that is the same for all scenarios:
        - vol(structure_name): volume of each structure
        - num_voxels(structure_name): number of dose points in each structure

    - data that varies across scenarios:
        - max_num_catheters: number of catheters used in each plan
        - max_num_dwells: number of dwell positions for each plan
        - time_build_cluster: time to build the cluster box
        - time_dose_genertion: time to generate dose
        - time_optimization_setup: time to setup optimization model
        - time_geometric_constraint: time to set geometric constraints
        - num_voxels(hotspots): number of dose points in the hotspots

    We report summary statistics for the anatomy and each scenario-specific metric.
    The data that is the same for all scenarios will be reported once in a csv file named
    `anatomy_stats.csv`. Scenario-specific mean and standard deviation will be reported
    in a separate `<metric>_stats.csv` file for each metric.
    There will also be figures for each metric, comparing the violin plots across different scenarios.
    all of the results are saved in `dir_out/setup-analysis`.

    ### Inputs:
    - `dir_out`: Path := the directory containing the optimization results.
    - `list_scenario_names`: list[str] := a list of scenario names to be analyzed.
    - `stats_file_name`: str := the name of the CSV file to save the analyzed statistics.

    ### Output:
    - None: The resutls of the analysis are written to:
    - `dir_out/setup-analysis/anatomy_stats.csv`: CSV file containing the anatomy 
    statistics that are the same for all scenarios.
    - `dir_out/setup-analysis/<metric>_stats.csv`: CSV file containing the mean and
    standard deviation for each scenario.
    - `dir_out/setup-analysis/metric.svg`: The figure for each metric, 
    comparing the violin plots across different scenarios.
    """
    scenario_df = []
    dir_analysis = dir_out / "setup-analysis"
    dir_analysis.mkdir(parents=True, exist_ok=True)
    anatomy_stats_file = dir_analysis / "anatomy_stats.csv"
    color_coding = {
        "perpendicular": "gray",
        "angled": "green",
        "curvilinear": "yellow"
    }

    for i, scenario_name in enumerate(list_scenario_names):
        scenario_data_df = pd.read_csv(dir_out / scenario_name / stats_file_name)
        aliases = {
        "vol(BODY)": ["vol(BODY_BRACHY)"],
        "vol(CTV)": ["vol(CTV_BRACHY)"],
        "vol(RECTUM)": ["vol(RECTUM_BRACHY)"],
        "vol(URETHRA)": ["vol(URETHRA_BRACHY)"],}
        if i == 0:
            for canonical, variants in aliases.items():
                for variant in variants:
                    scenario_data_df[canonical] = scenario_data_df[canonical].combine_first(
                        scenario_data_df.pop(variant))
            anatomy_columns = [
                col for col in scenario_data_df.columns
                if col.startswith("vol(") or col.startswith("num_voxels(")]
            anatomy_data_df = scenario_data_df[anatomy_columns]
            median_values = anatomy_data_df.median()
            iqr_values = anatomy_data_df.quantile(0.75) - anatomy_data_df.quantile(0.25)
            anatomy_stats = pd.DataFrame({
                "max": anatomy_data_df.max(),
                "min": anatomy_data_df.min(),
                "median": median_values,
                "iqr": iqr_values,
                "mean": anatomy_data_df.mean(),
                "std": anatomy_data_df.std()
            })
            anatomy_stats.to_csv(anatomy_stats_file, index=True)
        # set the color for the scenario
        scenario_data_df["color"] = color_coding.get(scenario_name.split("-")[0], "gray")
        scenario_df.append(scenario_data_df)
    scenario_df = pd.concat(scenario_df, ignore_index=True)
    metric_names_aliases = {
        "max_num_catheters": "Catheter Capacity",
        "max_num_dwells": "Dwell Capacity",
        "time_build_cluster": "Build Cluster Time [s]",
        "time_dose_generation": "Dose Generation Time [s]",
        "time_optimization_setup": "Optimization Setup Time [s]",
        "time_geometric_constraint": "Geometric Constraint Time [s]",
        "num_voxels(hotspots)": "Number of Hotspot Voxels"
    }
    def iqr(series):
        return series.quantile(0.75) - series.quantile(0.25)
    for metric in metric_names_aliases:
        if metric in scenario_df:
            metric_stats = (
                scenario_df.dropna(subset=[metric])
                .groupby("scenario")[metric]
                .agg(["mean", "std", "median", iqr, "max", "min"])
                .reset_index()
            )
        else:
            metric_stats = pd.DataFrame(columns=["scenario", "mean", "std", "median", "iqr", "max", "min"])
        metric_stats.to_csv(dir_analysis / f"{metric}_stats.csv", index=False)

    generate_violin_plots(scenario_df, metric_names_aliases, x_axis="scenario", dir_analysis=dir_analysis)

def generate_violin_plots(
    scenario_df,
    metric_names_aliases,
    dir_analysis,
    x_axis="scenario",):
    for metric, alias in metric_names_aliases.items():
        plt.rcParams.update({'font.size': 15})
        plt.figure(figsize=(10, 6))
        palette = {color: color for color in scenario_df["color"].dropna().unique()}
        ax = sns.violinplot(
            x=x_axis,
            y=metric,
            data=scenario_df,
            hue="color",
            palette=palette,
            dodge=False,
        )
        legend = ax.get_legend()
        if legend is not None:
            legend.remove()
        plt.ylabel(alias)
        plt.title(f"{alias}")
        plt.tight_layout()
        plt.xticks(rotation=15)
        plt.savefig(dir_analysis / f"{metric}_violin_plot.svg")
        plt.rcParams.update({'font.size': 18})
        plt.close()

def find_clinical_plan_with_minimum_catheters(
    scenarios,
    list_dcm,
    target_dose,
    dvh_metric_goals,
    optimization_config_list,
    dir_out
):
    r"""
    ### Purpose:
    - To find the minimum number of catheters that allows for clinically acceptable DVH metrics.
    this is bulk catheter recommendation and random sampling of the penalty weights.
    start with high number of catheters, then reduce the numbers.
    this should be done with dynamic constraints!
    """
    for scenario_name, config_cluster_box in scenarios.items():
        scenario_stats_list = []
        for dcm_dir in tqdm(
            list_dcm,
            desc=f"Processing {len(list_dcm)} patients for {scenario_name}",
            unit="patient",
        ):
            # XXX for debugging {
            # if "p10_body" not in dcm_dir.name:
            #     continue
            # }
            clusterbox_optim = _load_dicom_to_cluster_box_optim(
                dir_dcm=dcm_dir,
                target_dose=target_dose,
                dvh_metric_goals=dvh_metric_goals,
                optimization_config_list=optimization_config_list,
                config_cluster_box=config_cluster_box,
            )
            min_num_catheters = clusterbox_optim.plan.get_minimum_avg_num_catheters(
                dwell_reach_mm = 5.0
            )
            step = 1
            max_num_catheters = len(clusterbox_optim.get_physical_catheter_table())
            structure_names = ["CTV", "RECTUM", "URETHRA", "CONTROL_RING(CTV)"]
            parameter_space = {}
            for name in structure_names:
                if name == "CTV":
                    parameter_space[f"dose_voxel_goal({name})"] = [
                        target_dose,
                        target_dose*1.15
                    ]
                    parameter_space[f"penalty_weight_hotspot({name})"] = [1, 500]
                    parameter_space[f"hotspot_threshold({name})"] = [1.2, 1.5]
                    # parameter_space[f"penalty_weight_uniformity({name})"] = [1, 5]
                    # parameter_space[f"penalty_weight_variance_time({name})"] = [1, 5]
                    # parameter_space[f"penalty_weight_linear({name})"] = [500, 1000]
                    # parameter_space[f"penalty_weight_quadratic({name})"] = [1, 5]
                else:
                    parameter_space[f"penalty_weight_linear({name})"] = [1, 500]
                    # parameter_space[f"penalty_weight_quadratic({name})"] = [1, 5]
            # slack_objective_threshold={
                    # "D90%(CTV)": 0,
                    # "D2cc(RECTUM)": 0,
                    # "D10%(URETHRA)": -0.2,
                    # "D30%(URETHRA)": -0.2,
                    # "D1cc(RECTUM)":0,
                    # "D0.1cc(URETHRA)":0,
                    # "V150%(CTV)":0,
                    # }
            config_moo = Config_MOO(
                moo_class="MOO_Ax",
                sampler_name_id="qNEHVI",
                parameter_space=parameter_space,
                anchor_dvh_metric={"V100%(CTV)":90},
                # slack_objective_threshold=slack_objective_threshold,
                device="cuda",
                n_random_samples=100,
                use_random_samples_in_warmup=True,
                n_tuning_trials=0,
                trial_batch_size=4,
                top_plan_criteria={"D0.1cc(URETHRA)": "min"},
            )
            print("debug here")
            break
            run_sequential_catheter_optimization(
                cbox_optim=clusterbox_optim,
                range_num_physical_catheters=range(
                    min_num_catheters,
                    max_num_catheters,
                    step
                ),
                insert_catheters=False,
                dir_output=dir_out/scenario_name/dcm_dir.stem,
                config_moo=config_moo
            )

if __name__ == "__main__":
    list_dcm = list(Path("/home/ubuntu/YourLocalHome/Data/prostate/prostate-glen-2023").glob("*/"))
    dir_out = Path("temp_data/tg43/cat-optim")
    target_dose = 15
    dvh_metric_goals = {
        "D90%(CTV)": [">=", 100],
        "V150%(CTV)": ["<=", 40],
        "V100%(CTV)": [">=", 90],
        # GEC-ESTRO
        # "D2cc(RECTUM)": ["<=", 66],
        # "D10%(URETHRA)": ["<=", 113],
        # "D30%(URETHRA)": ["<=", 100],
        # RTOG
        "D1cc(RECTUM)": ["<=", 75],
        "D0.1cc(URETHRA)": ["<=", 125],
        # RTOG+
        # "D90%(CTV)": [">=", 95],
        "CI(CTV)": None,
        "HI(CTV)": None,
        "V200%(CTV)": None,
    }
    optimization_config_list=[
        Optimization_Config(
            structure_name="CTV",
            is_target=True,
            dose_voxel_goal=target_dose,
            penalty_weight_linear=300,
            penalty_weight_quadratic=1,
            penalty_weight_uniformity=1,
            penalty_weight_hotspot=1,
            hotspot_threshold=1.5,
            # penalty_weight_variance_time=1,
            mask_margin_mm=0,
            spacing_mm=3,
            catheter_recommendaion=True),
        Optimization_Config(
            structure_name="URETHRA",
            is_target=False,
            dose_voxel_goal=0,
            penalty_weight_linear=1,
            penalty_weight_quadratic=1,
            mask_margin_mm=0,
            spacing_mm=2),
        Optimization_Config(
            structure_name="RECTUM",
            is_target=False,
            dose_voxel_goal=0,
            penalty_weight_linear=1,
            penalty_weight_quadratic=1,
            mask_margin_mm=0,
            spacing_mm=3,
            ),
        Optimization_Config(
            structure_name="CONTROL_RING(CTV)",
            is_target=False,
            dose_voxel_goal=target_dose*0.5,
            penalty_weight_linear=1,
            penalty_weight_quadratic=1,
            mask_margin_mm=3,
            spacing_mm=3,
            ),
        ]

    scenarios = {
        # "perpendicular":
        #     Config_ClusterBox(
        #         num_physical_catheters=20,
        #         dose_grid_spacing=1.0,
        #         box_rotation_deg=0,
        #         insertion_point_spacing_mm=5,
        #         num_decision_planes=2,
        #         config_catheter_rotation=Config_Catheter_Rotation(
        #                 x_angle_max = 0,
        #                 y_angle_max = 0,
        #             ),
        #         oar_collision_margin_mm = 3,
        #         segment_collision_margin_mm = 5.1,
        #         box_margin_mm = [6, 6, 3],
        #         generation_mode = "cvt",
        #         ),
        # "angled-insertion-1":
        #     Config_ClusterBox(
        #         num_physical_catheters=20,
        #         dose_grid_spacing=1.0,
        #         box_rotation_deg=0,
        #         insertion_point_spacing_mm=5,
        #         num_decision_planes=2,
        #         config_catheter_rotation=Config_Catheter_Rotation(
        #                 x_angle_max = 5,
        #                 y_angle_max = 5,
        #             ),
        #         oar_collision_margin_mm = 3,
        #         segment_collision_margin_mm = 5.1,
        #         box_margin_mm = [6, 6, 3],
        #         generation_mode = "cvt",
        #         ),
        # "angled-insertion-2":
        #     Config_ClusterBox(
        #         num_physical_catheters=20,
        #         dose_grid_spacing=1.0,
        #         box_rotation_deg=0,
        #         insertion_point_spacing_mm=5,
        #         num_decision_planes=2,
        #         config_catheter_rotation=Config_Catheter_Rotation(
        #                 x_angle_max = 10,
        #                 y_angle_max = 10,
        #             ),
        #         oar_collision_margin_mm = 3,
        #         segment_collision_margin_mm = 5.1,
        #         box_margin_mm = [6, 6, 3],
        #         generation_mode = "cvt",
        #         ),
        # "angled-insertion-3":
        #     Config_ClusterBox(
        #         num_physical_catheters=20,
        #         dose_grid_spacing=1.0,
        #         box_rotation_deg=0,
        #         insertion_point_spacing_mm=5,
        #         num_decision_planes=2,
        #         config_catheter_rotation=Config_Catheter_Rotation(
        #                 x_angle_max = 15,
        #                 y_angle_max = 15,
        #             ),
        #         oar_collision_margin_mm = 3,
        #         segment_collision_margin_mm = 5.1,
        #         box_margin_mm = [6, 6, 3],
        #         generation_mode = "cvt",
        #         ),
        # "curvilinear-1":
        #     Config_ClusterBox(
        #         num_physical_catheters=20,
        #         dose_grid_spacing=1.0,
        #         box_rotation_deg=0,
        #         insertion_point_spacing_mm=5,
        #         num_decision_planes=4,
        #         config_catheter_rotation=Config_Catheter_Rotation(
        #                 x_angle_max = 5,
        #                 y_angle_max = 5,
        #             ),
        #         oar_collision_margin_mm = 3,
        #         segment_collision_margin_mm = 5.1,
        #         box_margin_mm = [6, 6, 3],
        #         generation_mode = "cvt",
        #         ),
        "curvilinear-2":
            Config_ClusterBox(
                num_physical_catheters=20,
                dose_grid_spacing=1.0,
                box_rotation_deg=0,
                insertion_point_spacing_mm=5,
                num_decision_planes=4,
                config_catheter_rotation=Config_Catheter_Rotation(
                        x_angle_max = 10,
                        y_angle_max = 10,
                    ),
                oar_collision_margin_mm = 3,
                segment_collision_margin_mm = 5.1,
                box_margin_mm = [6, 6, 3],
                generation_mode = "cvt",
                ),
        # "curvilinear-3":
        #     Config_ClusterBox(
        #         num_physical_catheters=20,
        #         dose_grid_spacing=1.0,
        #         box_rotation_deg=0,
        #         insertion_point_spacing_mm=5,
        #         num_decision_planes=4,
        #         config_catheter_rotation=Config_Catheter_Rotation(
        #                 x_angle_max = 15,
        #                 y_angle_max = 15,
        #             ),
        #         oar_collision_margin_mm = 3,
        #         segment_collision_margin_mm = 5.1,
        #         box_margin_mm = [6, 6, 3],
        #         generation_mode = "cvt",
        #         ),
        # "curvilinear-4":
        #     Config_ClusterBox(
        #         num_physical_catheters=20,
        #         dose_grid_spacing=1.0,
        #         box_rotation_deg=0,
        #         insertion_point_spacing_mm=5,
        #         num_decision_planes=3,
        #         config_catheter_rotation=Config_Catheter_Rotation(
        #                 y_angle_max = 5,
        #                 x_angle_max = 5,
        #             ),
        #         oar_collision_margin_mm = 3,
        #         segment_collision_margin_mm = 5.1,
        #         box_margin_mm = [6, 6, 3],
        #         generation_mode = "cvt",
        #         ),
        # "curvilinear-5":
        #     Config_ClusterBox(
        #         num_physical_catheters=20,
        #         dose_grid_spacing=1.0,
        #         box_rotation_deg=0,
        #         insertion_point_spacing_mm=5,
        #         num_decision_planes=3,
        #         config_catheter_rotation=Config_Catheter_Rotation(
        #                 y_angle_max = 10,
        #                 x_angle_max = 10,
        #             ),
        #         oar_collision_margin_mm = 3,
        #         segment_collision_margin_mm = 5.1,
        #         box_margin_mm = [6, 6, 3],
        #         generation_mode = "cvt",
        #         ),
        # "curvilinear-6":
        #     Config_ClusterBox(
        #         num_physical_catheters=20,
        #         dose_grid_spacing=1.0,
        #         box_rotation_deg=0,
        #         insertion_point_spacing_mm=5,
        #         num_decision_planes=3,
        #         config_catheter_rotation=Config_Catheter_Rotation(
        #                 y_angle_max = 15,
        #                 x_angle_max = 15,
        #             ),
        #         oar_collision_margin_mm = 3,
        #         segment_collision_margin_mm = 5.1,
        #         box_margin_mm = [6, 6, 3],
        #         generation_mode = "cvt",
        #         ),
    }
    # find_max_geometry_stats(
    #     scenarios = scenarios,
    #     list_dcm=list_dcm,
    #     target_dose=target_dose,
    #     dvh_metric_goals=dvh_metric_goals,
    #     optimization_config_list=optimization_config_list,
    #     dir_out=dir_out/"geometrical-capacity"
    #     )
    # analyze_geometry_stats(
    #     dir_out=dir_out,
    #     list_scenario_names=list(scenarios.keys()),
    # )
    find_clinical_plan_with_minimum_catheters(
        scenarios=scenarios,
        list_dcm=list_dcm,
        target_dose=target_dose,
        dvh_metric_goals=dvh_metric_goals,
        optimization_config_list=optimization_config_list,
        dir_out=dir_out/"minimum-catheter-plan"
    )