from config.GenConfig import GenConfig
import torch
from LCQO.Constant import *

class Config(GenConfig):
    def __init__(self):
        self.dropout = 0.3
        self.mlp_dropout = 0.3 
        self.head_size = 1
        self.ffn_dim = 256
        self.num_layers = 1
        self.device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu") 
        self.model_config = {
            'device': self.device,
            'type': (len(TYPE2IDX) + 1, 32),  # (input_dim, embed_dim)
            'pos': (5, 16),
            'dbEst': (4, 16),
            'height': (HEIGHTSIZE, 16),
            'filter': (NUM_FILTER_TYPES, 16),  # multi-hot filter type vector -> embed_dim
            'column': {
                'colDtype': (5, 16),
                'distribution': (9, 32),
                'meta': (18 + 4, 32),  # n_distinct, n_null, is_index, is_primary, is_foreign
                'size':32
            },
            'join': {'size':32},
        }
        self.hidden_dim = 128
        self.node_dim = self.hidden_dim - self.model_config['height'][1] # self.hidden_dim - self.model_config['height'][1]
        self.mlp_dim = 128   
        self.lqo_agent_path = self.checkpoint_dir
        self.test_sql_path = ['./workload/test_job_sql.pkl',
                                './workload/test_jobext_sql.pkl',
                                './workload/test_stats_sql.pkl',
                                './workload/test_tpcds_sql.pkl']
