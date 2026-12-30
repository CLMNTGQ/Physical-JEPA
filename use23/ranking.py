"""List both-block performance and sensitivity to omitting paired initializations."""
from statistics import mean

from commands import COMMANDS, HERE, KY, METHODS, NEURAL, SEEDS, rows

MODELS = METHODS + ('zero',)
CANDIDATE = 'interventions'
BLOCKS = ('1', '2')


def read_losses():
    data = rows(HERE/'fit_mse.csv')
    losses = {(r['mode'], r['model'], r['block'], r['seed']): r for r in data}
    expected = {(mode, model, block, seed)
                for mode in KY for model in MODELS for block in BLOCKS
                for seed in (SEEDS if model in NEURAL else ('',))}
    if set(losses) != expected or len(data) != len(expected):
        raise ValueError('Missing, duplicate or unrecognized fit')
    return losses


def error(losses, mode, speed, model, block, omit=None):
    seeds = SEEDS if model in NEURAL else ('',)
    return mean(float(losses[mode, model, block, seed][speed]) for seed in seeds if seed != omit)


def ranking(losses, mode, speed, omit=None):
    return [{model: error(losses, mode, speed, model, block, omit) for model in MODELS}
            for block in BLOCKS]


def wins(scores):
    return all(all(block[CANDIDATE] < block[m] for m in MODELS if m != CANDIDATE)
               for block in scores)


if __name__ == '__main__':
    data = read_losses()
    print('mode,command_m_s,best_block_1,best_block_2,wins_both,omissions_winning_both')
    for mode in KY:
        for speed in COMMANDS:
            scores = ranking(data, mode, speed)
            best = [min(block, key=block.get) for block in scores]
            n = sum(wins(ranking(data, mode, speed, seed)) for seed in SEEDS)
            print(mode, speed, *best, int(wins(scores)), n, sep=',')
