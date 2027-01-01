import argparse

from ai.training import Trainer


MODEL_COLOURS = {
    "myNetwork":(219, 108, 70),
    "model1": (255, 50, 50),
    "model2": (50, 220, 80),
    "model3": (30, 100, 255) ,
    "model4": (180, 80, 255),
}


ALL_MODELS = [
    "myNetwork.pth",
    "model1.pth",
    "model2.pth",
    "model3.pth",
    "model4.pth",
]


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--models",
        nargs="+",
        help="Model filenames to train; required unless evaluating"
    )

    parser.add_argument(
        "--episodes",
        type=int,
        default=500
    )

    parser.add_argument(
        "--max-steps",
        type=int,
        default=3000,
        help="Maximum simulation frames per episode"
    )

    parser.add_argument(
        "--render",
        action="store_true"
    )

    parser.add_argument(
        "--track",
        help="Track PNG filename from the tracks folder (random by default)"
    )

    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--evaluate",
        action="store_true",
        help="Evaluate saved model checkpoints without training or saving"
    )
    mode.add_argument(
        "--resume",
        action="store_true",
        help="Continue training the selected model from its saved checkpoint"
    )

    args = parser.parse_args()

    if args.evaluate:
        model_names = args.models or ALL_MODELS
    else:
        if args.models is None:
            parser.error("Training requires model selection via --models.")
        model_names = args.models

    trainer = Trainer(
        model_names=model_names,
        render=args.render,
        track_file=args.track,
        evaluation=args.evaluate,
        resume=args.resume,
        model_colours=MODEL_COLOURS
    )

    trainer.episodes = args.episodes
    trainer.max_steps = args.max_steps

    trainer.train()


if __name__ == "__main__":

    main()