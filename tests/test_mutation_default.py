import pytest
from main import Config
from utils.mutation import default_mutation_epsilon


@pytest.mark.parametrize('settings,expected',[
    ({'problem':'qubo','n':128},.075),
    ({'problem':'nk','n':128,'epistasis':4},.075),
    ({'problem':'nasbench101','n':26},.075),
    ({'problem':'qubo','n':256},.0375),
    ({'problem':'labs','n':64},.075),
    ({'problem':'graph-coloring','n':95,'colors':7},4.8/(95*(1-1/7))),
    ({'problem':'nk3','n':128},4.8/(128*(1-1/3))),
])
@pytest.mark.parametrize('algorithm',['icon-c','icon-g','sequential-ct-nll','acquisition-ppo','acquisition-nll'])
def test_default_uses_encoding_cardinalities(settings,expected,algorithm):
    c=Config(algorithm=algorithm,teacher_prior='mutation',**settings).validate()
    assert c.teacher_mutation_eps==pytest.approx(expected)
    assert c.to_dict()['teacher_mutation_eps']==c.teacher_mutation_eps
    explicit=Config(algorithm=algorithm,teacher_prior='mutation',teacher_mutation_eps=.075,**settings).validate()
    assert explicit.teacher_mutation_eps==.075


def test_expected_change_budget_and_inactive_default():
    sizes=(2,)*21+(3,)*5
    assert default_mutation_epsilon(sizes)==.075
    assert default_mutation_epsilon((2,)*256)*128==pytest.approx(4.8)
    assert Config().validate().teacher_mutation_eps==.05  # inactive field, not serialized
    assert 'teacher_mutation_eps' not in Config().to_dict()
