from counterfact.zoo import model_zoo


def test_zoo_members_construct_with_names():
    zoo = model_zoo()
    assert len(zoo) >= 10
    for make in zoo.values():
        m = make(0)
        assert hasattr(m, "fit") and hasattr(m, "predict_cate")
