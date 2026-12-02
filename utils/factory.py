from methods.duct import DUCT
from methods.l2p_duct import L2P_DUCT
from methods.pwp_duct import PWP_DUCT
from methods.wpm_duct import WPM_DUCT
from methods.wfp_duct import WFP_DUCT
from methods.wfpr_duct import WFPR_DUCT
from methods.wfpk_duct import WFPK_DUCT
from methods.wfp_cost_duct import WFP_COST_DUCT
from methods.wfp_fd_duct import WFP_FD_DUCT
from methods.wfp_mi_duct import WFP_MI_DUCT
from methods.wfp_prior_duct import WFP_PRIOR_DUCT
from methods.duct_all import DUCT_ALL
from methods.geods_forget import GEODS_forget
from methods.geods_adapter import GEODS_adapter
from methods.geods_dil import GEODS_DIL
from methods.eworldpro_fast import EworldPRO_fast


def get_model(model_name, args):
    name = model_name.lower()
    options = {
            'duct': DUCT,
            'l2p_duct': L2P_DUCT,
            'pwp_duct': PWP_DUCT,
            'wpm_duct': WPM_DUCT,
            'wfp_duct': WFP_DUCT,
            'wfpr_duct': WFPR_DUCT,
            'wfpk_duct': WFPK_DUCT,
            'wfp_cost_duct': WFP_COST_DUCT,
            'wfp_fd_duct': WFP_FD_DUCT,
            'wfp_mi_duct': WFP_MI_DUCT,
            'wfp_prior_duct': WFP_PRIOR_DUCT,
            'duct_all': DUCT_ALL,
            'geods_forget': GEODS_forget,
            'geods_adapter': GEODS_adapter,
            'geods_dil': GEODS_DIL,
            'eworldpro_fast': EworldPRO_fast,
            }
    return options[name](args)

