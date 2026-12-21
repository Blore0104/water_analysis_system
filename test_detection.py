from pprint import pprint

from src.detection.predictor import Predictor


def main():

    predictor = Predictor()

    image = "data/input/test.tif"

    results = predictor.predict(image)

    print()

    print("=" * 60)

    print("检测结果")

    print("=" * 60)

    for obj in results:

        pprint(obj.to_dict())


if __name__ == "__main__":

    main()