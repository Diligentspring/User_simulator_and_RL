import ast
from argparse import Namespace
import torch
import utils
from model.simulator.ResponseLeaveModel_twotower_tarrein import ResponseLeaveModel_twotower_tarrein
from reader.MixLeaveReader import MixLeaveReader


def read_simulator_args(log_path):
    """Read the two argparse records without executing Python from a log."""
    def parse(line):
        node = ast.parse(line.strip(), mode='eval').body
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id == 'Namespace' and not node.args):
            raise ValueError('Expected a simulator log starting with two Namespace records')
        return Namespace(**{kw.arg: ast.literal_eval(kw.value) for kw in node.keywords})

    with open(log_path, encoding='utf-8') as log:
        classes, args = parse(log.readline()), parse(log.readline())
    if classes.reader != MixLeaveReader.__name__ or classes.model != ResponseLeaveModel_twotower_tarrein.__name__:
        raise ValueError('The log must come from run_train_simulator.sh')
    return args


class BaseRLEnvironment:

    @staticmethod
    def parse_model_args(parser):
        parser.add_argument('--max_step_per_episode', type=int, default=100, help='max number of iteration allowed in each episode')
        parser.add_argument('--initial_temper', type=float, default=10, help='initial temper of users')
        return parser

    def __init__(self, args):
        self.device = args.device
        super().__init__()
        self.max_step_per_episode = args.max_step_per_episode
        self.initial_temper = args.initial_temper

    def reset(self, params):
        pass

    def step(self, action):
        pass

    def get_user_model(self, log_path, device, from_load=True):
        model_args = read_simulator_args(log_path)
        checkpoint = torch.load(model_args.model_path + '.checkpoint', map_location='cpu', weights_only=True)
        reader_stats = checkpoint['reader_stats']
        model = ResponseLeaveModel_twotower_tarrein(model_args, reader_stats, device)
        if from_load:
            model.load_state_dict(checkpoint['model_state_dict'])
        model = model.to(device).eval().requires_grad_(False)
        return reader_stats, model, model_args

    def get_reader(self, log_path):
        training_args = read_simulator_args(log_path)
        return MixLeaveReader(training_args), training_args

    def get_observation_from_batch(self, sample_batch):
        sample_batch = utils.wrap_batch(sample_batch, device=self.device)
        profile = {'user_id': sample_batch['user_id']}
        for k, v in sample_batch.items():
            if 'uf_' in k:
                profile[k] = v
        history = {'history': sample_batch['history']}
        for k, v in sample_batch.items():
            if 'history_' in k:
                history[k] = v
        return {'user_profile': profile, 'user_history': history}
