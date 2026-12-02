from methods.emworld import EMWORLD


def get_model(model_name, args):
    name = model_name.lower()
    options = {
            'emworld': EMWORLD,
            }
    return options[name](args)

