import Foundation

/// A user profile.
class Profile: Model, Codable {
    var name: String = ""

    init(name: String) {
        self.name = name
    }

    func display() -> String {
        return format(name) + self.suffix()
    }
}

struct Point {
    var x: Int
}

enum Direction { case up, down }

protocol Drawable {
    func draw()
}

extension Profile {
    func suffix() -> String { return "!" }
}

func format(_ s: String) -> String {
    return s.uppercased()
}
